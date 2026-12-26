use crate::hle::d3d12x::memory_report::Segment;
use crate::hle::d3d12x::vram::local_budget::{
    check_ceilings, effective_local_ceiling, evaluate_hard_pressure, exceeds_budget,
    format_hard_reclaim_status_line, host_memory_allows_l0, host_ram_allows_l0, parse_budget_bytes,
    parse_hard_reclaim_enabled, parse_local_budget_auto, parse_prereserve_enabled,
    parse_residency_headroom, parse_soft_l0_cap, parse_soft_l0_commit_floor,
    parse_soft_l0_host_floor, parse_soft_l0_margin, proactive_total_margin_bytes,
    reclaim_backoff_cooldown, reclaim_scope_for_sample, resolve_config,
    resolve_config_with_os_margin, set_test_host_memory_avail, set_test_prereserve_enabled,
    should_open_budget_retries, should_soft_spill_to_l0, soft_l0_cap_allows,
    test_open_retries_finished, total_residency_fits, BudgetConfig, CheckDecision, HeadroomSetting,
    HostMemoryAvail, LocalBudgetTracker, MemorySample, RefusalLog, RefusalReason, CACHE_TTL,
    DEFAULT_LOCAL_OS_MARGIN_BYTES, DEFAULT_SOFT_L0_CAP_BYTES, DEFAULT_SOFT_L0_COMMIT_FLOOR_BYTES,
    DEFAULT_SOFT_L0_HOST_FLOOR_BYTES, DEFAULT_SOFT_L0_MARGIN_BYTES,
    PROACTIVE_EXTRA_HEADROOM_BYTES, PROACTIVE_TOTAL_MARGIN_BYTES, RECLAIM_COOLDOWN,
    RECLAIM_COOLDOWN_MAX, RECLAIM_GOOD_YIELD_BYTES, RECLAIM_LOW_YIELD_BYTES, REFUSAL_LOG_INTERVAL,
};
use super::*;
use std::cell::Cell;
use std::sync::mpsc;

const MB: u64 = 1 << 20;

const fn local_seg(usage: u64) -> Segment {
    Segment { usage, budget: 0 }
}

#[test]
fn parse_local_budget_env_values() {
    assert_eq!(parse_budget_bytes(None), None);
    assert_eq!(parse_budget_bytes(Some("")), None);
    assert_eq!(parse_budget_bytes(Some("   ")), None);
    assert_eq!(parse_budget_bytes(Some("0")), None);
    assert_eq!(parse_budget_bytes(Some(" 0 ")), None);
    assert_eq!(parse_budget_bytes(Some("-100")), None);
    assert_eq!(parse_budget_bytes(Some("7400MB")), None);
    assert_eq!(parse_budget_bytes(Some(&u64::MAX.to_string())), None, "overflow on << 20 must disable cleanly");
    assert_eq!(parse_budget_bytes(Some("1")), Some(1 * MB));
    assert_eq!(parse_budget_bytes(Some("7400")), Some(7400 * MB));
    assert_eq!(parse_budget_bytes(Some("  7400 \t ")), Some(7400 * MB));
}

#[test]
fn exceeds_local_budget_pure_boundaries() {
    let budget = 7400 * MB;
    let heap = 16 * MB;
    assert!(!exceeds_budget(7000 * MB, heap, budget));
    assert!(!exceeds_budget(budget - heap, heap, budget), "exact fit at ceiling is allowed");
    assert!(exceeds_budget(budget - heap + 1, heap, budget), "1 byte past ceiling exceeds budget");
    assert!(exceeds_budget(7401 * MB, heap, budget));
    assert!(!exceeds_budget(8235 * MB, heap, 0), "zero budget disables capping");
    assert!(exceeds_budget(u64::MAX - 8, heap, budget), "u64 addition must saturate, never wrap");
}

#[test]
fn cached_reader_reuses_sample_within_ttl_and_refreshes_after() {
    let mut tracker = LocalBudgetTracker::new();
    let t0 = Instant::now();
    let budget = 7400 * MB;
    let heap = 16 * MB;
    let queries = Cell::new(0u32);
    let mut query = || {
        queries.set(queries.get() + 1);
        Some(7000 * MB)
    };

    assert_eq!(tracker.check(t0, heap, budget, &mut query), CheckDecision::Allow);
    assert_eq!(queries.get(), 1);

    // Hot-path checks within the 100 ms TTL must not re-query DXGI.
    assert_eq!(tracker.check(t0 + Duration::from_millis(1), heap, budget, &mut query), CheckDecision::Allow);
    assert_eq!(tracker.check(t0 + Duration::from_millis(50), heap, budget, &mut query), CheckDecision::Allow);
    assert_eq!(tracker.check(t0 + CACHE_TTL - Duration::from_millis(1), heap, budget, &mut query), CheckDecision::Allow);
    assert_eq!(queries.get(), 1, "hot path must reuse cached sample inside TTL");

    // Once TTL expires, the next check performs a fresh DXGI query.
    assert_eq!(tracker.check(t0 + CACHE_TTL, heap, budget, &mut query), CheckDecision::Allow);
    assert_eq!(queries.get(), 2, "expired sample must refresh from DXGI");
}

#[test]
fn note_alloc_catches_burst_overshoot_within_ttl_and_confirms_real_usage() {
    let mut tracker = LocalBudgetTracker::new();
    let t0 = Instant::now();
    let budget = 7400 * MB;
    let heap = 16 * MB;
    let queries = Cell::new(0u32);

    // Initial sample: 7370 MB (under budget).
    let d0 = tracker.check(t0, heap, budget, || {
        queries.set(queries.get() + 1);
        Some(7370 * MB)
    });
    assert_eq!(d0, CheckDecision::Allow);
    tracker.note_alloc(heap); // estimate = 7386 MB
    assert_eq!(queries.get(), 1);

    // Second 16 MB heap within TTL pushes estimate to 7402 MB > 7400 MB.
    // Confirm against DXGI first: if true usage dropped to 7350 MB, allow without refusing.
    let d1 = tracker.check(t0 + Duration::from_millis(10), heap, budget, || {
        queries.set(queries.get() + 1);
        Some(7350 * MB)
    });
    assert_eq!(d1, CheckDecision::Allow);
    assert_eq!(queries.get(), 2, "estimated crossing must confirm against real DXGI usage");

    // Burst three 16 MB heaps + confirm that real usage actually crossed (7390 MB).
    tracker.note_alloc(heap);
    tracker.note_alloc(heap);
    tracker.note_alloc(heap);
    let d2 = tracker.check(t0 + Duration::from_millis(20), heap, budget, || {
        queries.set(queries.get() + 1);
        Some(7390 * MB)
    });
    assert_eq!(
        d2,
        CheckDecision::Refuse {
            before: MemorySample::local_only(7390 * MB),
            reason: RefusalReason::Local { local_usage: 7390 * MB, local_budget: budget },
            refusals: 1,
            log_refusal: Some(RefusalLog { refusals: 1, suppressed: 0 }),
            request_reclaim: true,
        }
    );
    assert_eq!(queries.get(), 3);
}

#[test]
fn over_budget_refuses_and_requests_async_reclaim_once_then_allows_after_reclaim() {
    let mut tracker = LocalBudgetTracker::new();
    let t0 = Instant::now();
    let budget = 7400 * MB;
    let cfg = BudgetConfig::local_only(budget);
    let heap = 16 * MB;

    // 1. First over-budget check refuses immediately and requests async reclaim.
    let d0 = tracker.check(t0, heap, budget, || Some(7420 * MB));
    assert_eq!(
        d0,
        CheckDecision::Refuse {
            before: MemorySample::local_only(7420 * MB),
            reason: RefusalReason::Local { local_usage: 7420 * MB, local_budget: budget },
            refusals: 1,
            log_refusal: Some(RefusalLog { refusals: 1, suppressed: 0 }),
            request_reclaim: true,
        }
    );

    // 2. While async reclaim is pending, a second check refuses WITHOUT queuing a duplicate reclaim.
    let d1 = tracker.check(t0 + Duration::from_millis(2), heap, budget, || unreachable!("cached"));
    assert_eq!(
        d1,
        CheckDecision::Refuse {
            before: MemorySample::local_only(7420 * MB),
            reason: RefusalReason::Local { local_usage: 7420 * MB, local_budget: budget },
            refusals: 2,
            log_refusal: None,
            request_reclaim: false,
        }
    );

    // 3. Worker finishes reclaim freeing 120 MB -> fresh usage 7300 MB fits under 7400 MB.
    let freed = tracker.finish_reclaim_sample(
        t0 + Duration::from_millis(5),
        MemorySample::local_only(7420 * MB),
        heap,
        cfg,
        RefusalReason::Local { local_usage: 7420 * MB, local_budget: budget },
        Some(MemorySample::local_only(7300 * MB)),
    );
    assert_eq!(freed, 120 * MB);
    assert_eq!(tracker.totals(), (120 * MB, 2));

    // 4. Next check reuses the fresh sample (0 extra DXGI queries) and allows.
    let retry_queries = Cell::new(0u32);
    let d2 = tracker.check(t0 + Duration::from_millis(6), heap, budget, || {
        retry_queries.set(retry_queries.get() + 1);
        Some(9999 * MB)
    });
    assert_eq!(d2, CheckDecision::Allow);
    assert_eq!(retry_queries.get(), 0, "post-reclaim check must reuse fresh worker sample");

    // 5. Because reclaim succeeded, cooldown is clear: crossing again after TTL requests reclaim immediately.
    let d3 = tracker.check(t0 + CACHE_TTL + Duration::from_millis(10), heap, budget, || Some(7410 * MB));
    assert!(matches!(d3, CheckDecision::Refuse { request_reclaim: true, .. }));
}

#[test]
fn over_budget_rate_limits_logs_and_respects_reclaim_cooldown() {
    let mut tracker = LocalBudgetTracker::new();
    let t0 = Instant::now();
    let budget = 7400 * MB;
    let cfg = BudgetConfig::local_only(budget);
    let heap = 16 * MB;

    // 1. First refusal requests async reclaim and emits the first warning line.
    assert_eq!(
        tracker.check(t0, heap, budget, || Some(7450 * MB)),
        CheckDecision::Refuse {
            before: MemorySample::local_only(7450 * MB),
            reason: RefusalReason::Local { local_usage: 7450 * MB, local_budget: budget },
            refusals: 1,
            log_refusal: Some(RefusalLog { refusals: 1, suppressed: 0 }),
            request_reclaim: true,
        }
    );

    // 2. Worker reclaims 30 MB -> still 7420 + 16 > 7400 -> arms 1 s reclaim cooldown.
    let t_reclaim = t0 + Duration::from_millis(5);
    let freed = tracker.finish_reclaim_sample(
        t_reclaim,
        MemorySample::local_only(7450 * MB),
        heap,
        cfg,
        RefusalReason::Local { local_usage: 7450 * MB, local_budget: budget },
        Some(MemorySample::local_only(7420 * MB)),
    );
    assert_eq!(freed, 30 * MB);

    // 3. Hot-path checks inside 100 ms TTL refuse with 0 DXGI queries, no reclaim, and suppressed logs.
    let queries = Cell::new(0u32);
    for (idx, ms) in [10u64, 20, 40, 80].into_iter().enumerate() {
        assert_eq!(
            tracker.check(t_reclaim + Duration::from_millis(ms), heap, budget, || {
                queries.set(queries.get() + 1);
                Some(7420 * MB)
            }),
            CheckDecision::Refuse {
                before: MemorySample::local_only(7420 * MB),
                reason: RefusalReason::Local { local_usage: 7420 * MB, local_budget: budget },
                refusals: 2 + idx as u64,
                log_refusal: None,
                request_reclaim: false,
            }
        );
    }
    assert_eq!(queries.get(), 0, "refusals inside TTL must not re-query DXGI");
    assert_eq!(tracker.totals(), (30 * MB, 5));

    // 4. After 100 ms TTL but inside 1 s cooldown: refreshes DXGI, still refuses without requesting reclaim.
    let t_ttl = t_reclaim + CACHE_TTL + Duration::from_millis(5);
    assert_eq!(
        tracker.check(t_ttl, heap, budget, || {
            queries.set(queries.get() + 1);
            Some(7420 * MB)
        }),
        CheckDecision::Refuse {
            before: MemorySample::local_only(7420 * MB),
            reason: RefusalReason::Local { local_usage: 7420 * MB, local_budget: budget },
            refusals: 6,
            log_refusal: None,
            request_reclaim: false,
        }
    );
    assert_eq!(queries.get(), 1);

    // 5. After 1 s cooldown & 1 s log interval: requests reclaim again and logs with suppressed count.
    let t_cool = t_reclaim + RECLAIM_COOLDOWN.max(REFUSAL_LOG_INTERVAL) + Duration::from_millis(10);
    assert_eq!(
        tracker.check(t_cool, heap, budget, || Some(7420 * MB)),
        CheckDecision::Refuse {
            before: MemorySample::local_only(7420 * MB),
            reason: RefusalReason::Local { local_usage: 7420 * MB, local_budget: budget },
            refusals: 7,
            log_refusal: Some(RefusalLog { refusals: 7, suppressed: 5 }),
            request_reclaim: true,
        }
    );
    let _ = tracker.finish_reclaim_sample(
        t_cool + Duration::from_millis(5),
        MemorySample::local_only(7420 * MB),
        heap,
        cfg,
        RefusalReason::Local { local_usage: 7420 * MB, local_budget: budget },
        Some(MemorySample::local_only(7420 * MB)),
    );

    // 6. Once DXGI drops back under budget after TTL, allows immediately and clears cooldown.
    let t_ok = t_cool + CACHE_TTL + Duration::from_millis(20);
    assert_eq!(tracker.check(t_ok, heap, budget, || Some(7200 * MB)), CheckDecision::Allow);
    assert!(matches!(
        tracker.check(t_ok + CACHE_TTL + Duration::from_millis(1), heap, budget, || Some(7410 * MB)),
        CheckDecision::Refuse { request_reclaim: true, .. }
    ));
}

#[test]
fn apply_poll_sample_preserves_reclaim_cooldown() {
    let mut tracker = LocalBudgetTracker::new();
    let t0 = Instant::now();
    let budget = 7400 * MB;
    let cfg = BudgetConfig::local_only(budget);
    let heap = 64 * MB;

    // Initial refusal triggers reclaim; reclaim ends still over budget -> arms RECLAIM_COOLDOWN.
    assert!(matches!(
        tracker.check(t0, heap, budget, || Some(7450 * MB)),
        CheckDecision::Refuse { request_reclaim: true, .. }
    ));
    let _ = tracker.finish_reclaim_sample(
        t0 + Duration::from_millis(5),
        MemorySample::local_only(7450 * MB),
        heap,
        cfg,
        RefusalReason::Local { local_usage: 7450 * MB, local_budget: budget },
        Some(MemorySample::local_only(7420 * MB)),
    );

    // 250 ms later, timer poll observes usage in (budget - 64 MB, budget - 4 MB]:
    // cache updates to 7380 MB, but cooldown MUST NOT be cleared so 64 MB check stays suppressed.
    let t_poll = t0 + Duration::from_millis(250);
    assert_eq!(
        tracker.apply_poll_sample(t_poll, Some(MemorySample::local_only(7380 * MB))),
        Some(MemorySample::local_only(7380 * MB))
    );
    assert!(matches!(
        tracker.check(t_poll + Duration::from_millis(1), heap, budget, || panic!("must hit fresh poll cache")),
        CheckDecision::Refuse { request_reclaim: false, .. }
    ));
}

#[test]
fn dxgi_query_failure_fails_open() {
    let mut tracker = LocalBudgetTracker::new();
    let t0 = Instant::now();
    assert_eq!(tracker.check(t0, 16 * MB, 7400 * MB, || None), CheckDecision::Allow);
    assert_eq!(tracker.totals(), (0, 0));
}

#[test]
fn periodic_status_line_reports_reclaim_refusals_and_fallbacks() {
    let mut tracker = LocalBudgetTracker::new();
    let t0 = Instant::now();
    let budget = 7400 * MB;
    let cfg = BudgetConfig::local_only(budget);
    let heap = 16 * MB;

    assert_eq!(tracker.status_line(cfg, None, None), None, "no status line before any local usage is known");

    let _ = tracker.check(t0, heap, budget, || Some(7450 * MB));
    let _ = tracker.finish_reclaim_sample(
        t0 + Duration::from_millis(1),
        MemorySample::local_only(7450 * MB),
        heap,
        cfg,
        RefusalReason::Local { local_usage: 7450 * MB, local_budget: budget },
        Some(MemorySample::local_only(7402 * MB)),
    );
    for i in 0..2 {
        let _ = tracker.check(t0 + Duration::from_millis(2 + i), heap, budget, || Some(7402 * MB));
    }
    tracker.note_fallback_committed(12 * MB);
    tracker.note_fallback_committed(4 * MB);
    tracker.note_fallback_arena(32 * MB);
    tracker.note_remap_refused_target();
    tracker.note_remap_refused_attempt();
    tracker.note_remap_refused_attempt();
    tracker.note_buffer_tiles_refused(4);

    assert_eq!(
        tracker.status_line(cfg, Some(local_seg(7392 * MB)), None).as_deref(),
        Some(
            "local budget: local 7392 MB, budget 7400 MB, reclaimed 48 MB (+48 MB), refusals 3 (+3); fallback committed 2 / 16 MB, arena 1 / 32 MB; refused remap 1 (2 attempts), buffer tiles 4"
        )
    );

    for i in 0..2 {
        let _ = tracker.check(t0 + Duration::from_millis(10 + i), heap, budget, || Some(7402 * MB));
    }
    assert_eq!(
        tracker.status_line(cfg, Some(local_seg(7380 * MB)), None).as_deref(),
        Some(
            "local budget: local 7380 MB, budget 7400 MB, reclaimed 48 MB (+0 MB), refusals 5 (+2); fallback committed 2 / 16 MB, arena 1 / 32 MB; refused remap 1 (2 attempts), buffer tiles 4"
        )
    );
}

/// Real call-site test driving `vram::alloc_pool_heap` while holding `PAGES.lock()`:
/// - over budget returns `PoolHeapAlloc::RefusedBudget` immediately without blocking or
///   deadlocking on `PAGES`;
/// - reclaim runs strictly on the dedicated `ucl-local-reclaim` thread (`worker_tid != caller_tid`),
///   NEVER inline on the calling thread;
/// - once `ucl-local-reclaim` refreshes usage below the ceiling, the next `alloc_pool_heap` succeeds.
#[test]
fn alloc_pool_heap_budget_refusal_runs_reclaim_off_calling_thread_under_pages_lock() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    let caller_tid = std::thread::current().id();
    let done_before = test_local_reclaim_finished_count();
    let usage = Arc::new(AtomicU64::new(7450 * MB));
    let usage_hook = Arc::clone(&usage);
    let (tx, rx) = mpsc::channel();
    let _hook = set_test_local_reclaim_hook(move |worker_tid, before, alloc| {
        usage_hook.store(7300 * MB, Ordering::Release);
        let _ = tx.send((worker_tid, before, alloc));
        Some(7300 * MB)
    });
    let usage_query = Arc::clone(&usage);
    let _budget = set_test_local_budget(Some(7400 * MB), Some(Box::new(move || Some(usage_query.load(Ordering::Acquire)))));

    // Hold `PAGES.lock()` across `alloc_pool_heap` just as `Pages::bind_range` / `map_levels` /
    // `remap_if_unmapped` do in production.
    {
        let _pages_guard = PAGES.lock().unwrap();
        let alloc = unsafe { alloc_pool_heap(&dev, 256) };
        assert!(
            matches!(alloc, PoolHeapAlloc::RefusedBudget),
            "over-budget alloc_pool_heap must refuse immediately while PAGES is locked"
        );
    }

    let (worker_tid, before, alloc) = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("ucl-local-reclaim worker must run asynchronously");
    assert_ne!(worker_tid, caller_tid, "reclaim must never run inline on the gate's calling thread");
    assert_eq!(before, 7450 * MB);
    assert_eq!(alloc, 16 * MB);

    // Wait for `ucl-local-reclaim` to complete `finish_reclaim_sample` before verifying or dropping
    // guards (prevents late tracker writes leaking into the next serialized test).
    wait_for_test_local_reclaim_finish(done_before, Duration::from_secs(5));
    let line = local_budget_status_line(Some(local_seg(7300 * MB)), None).expect("status line");
    assert!(line.contains("reclaimed 150 MB"), "got: {line}");

    let got = unsafe { alloc_pool_heap(&dev, 1) };
    assert!(matches!(got, PoolHeapAlloc::Heap(_)), "after async reclaim drops usage under budget, alloc_pool_heap must succeed");
}

#[test]
fn fallback_refusal_flag_is_consume_once_and_gated_by_budget() {
    use crate::hle::d3d12x::vram::local_budget::{
        clear_budget_refused_place, mark_budget_refused_place, note_fallback_arena,
        note_fallback_committed, take_budget_refused_place,
    };

    clear_budget_refused_place();
    assert!(!take_budget_refused_place());
    mark_budget_refused_place();
    assert!(take_budget_refused_place());
    assert!(!take_budget_refused_place(), "take_budget_refused_place must consume the flag");
    mark_budget_refused_place();
    clear_budget_refused_place();
    assert!(!take_budget_refused_place());

    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    // Unset budget: fallback counters stay zero and status_line returns None.
    {
        let _off = set_test_local_budget(None, None);
        note_fallback_committed(8 * MB);
        note_fallback_arena(16 * MB);
        assert_eq!(local_budget_status_line(Some(local_seg(1000 * MB)), None), None);
    }

    // Active budget: fallback counters accumulate and appear on status_line.
    {
        let _on = set_test_local_budget(Some(7400 * MB), None);
        note_fallback_committed(8 * MB);
        note_fallback_arena(16 * MB);
        let line = local_budget_status_line(Some(local_seg(7300 * MB)), None).expect("status line");
        assert!(line.contains("fallback committed 1 / 8 MB, arena 1 / 16 MB"), "got: {line}");
    }
}

/// Real end-to-end call-site test for `placements::note_use` / `placements::released` +
/// `vram::remap_if_unmapped` under `UCL_LOCAL_BUDGET`:
/// 1. Over-budget refusal leaves the target pending-remap in `placements` (NOT permanently mapped
///    with NULL tiles) and increments `refused remap` on the 2 s status line;
/// 2. Next `placements::note_use` retries and remaps once usage drops under budget;
/// 3. A refusal during `placements::released` is automatically retried on the `ucl-local-reclaim`
///    worker's usage-dropped edge without requiring another `note_use`.
#[test]
fn refused_remap_if_unmapped_retries_on_note_use_and_post_reclaim() {
    use crate::hle::d3d12x::placements::{self, Backing, Kind};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let dev_key = dev.as_raw() as usize;

    unsafe {
        let Some(pages) = Pages::new(&dev) else {
            return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let make_res = || -> ID3D12Resource {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).expect("CreateReservedResource");
            r.unwrap()
        };
        let res_a = make_res();
        let res_b = make_res();
        let res_c = make_res();
        let mut total = 0u32;
        dev.GetResourceTiling(&res_a, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
        assert!(total >= 1);

        let raw_a = res_a.as_raw() as usize;
        let raw_b = res_b.as_raw() as usize;
        let raw_c = res_c.as_raw() as usize;
        let va_a = 0x33_0000_0000usize;
        let span_a = total as usize * PAGE;

        let prev_pages = {
            let mut g = PAGES.lock().unwrap();
            let mut p = pages;
            p.targets.insert(
                raw_a,
                Target {
                    va: va_a,
                    console_bytes: Some(span_a as u64),
                    total,
                    mapped: false,
                    used: Vec::new(),
                    used_extra: Vec::new(),
                    levels: None,
                    texels: None,
                    recycle: None,
                    touch_mask: 0,
                    upload_skipped_while_unmapped: false,
                },
            );
            g.insert(dev_key, Some(p))
        };

        // Register A, then supersede A with overlapping B at a different VA (`same_view == false`).
        assert!(total >= 2, "256x256 RGBA8 target must span at least 2 tiles");
        let _ = placements::placed(raw_a, va_a, (va_a, va_a + span_a), Backing::Pages(dev_key), Kind::Target, &desc);
        let _ = placements::placed(raw_b, va_a + PAGE, (va_a + PAGE, va_a + 2 * PAGE), Backing::Pages(dev_key), Kind::Target, &desc);
        assert!(placements::is_superseded(raw_a));

        // 1. Over budget -> `note_use(A)` hits `RefusedBudget`; worker simulates still over budget
        //    (7420 MB) so it does not auto-remap yet. Pending entries stay out of `any_superseded()`
        //    and repeated `note_use(A)` at the same epoch does ZERO retry storm under `PAGES`.
        struct HookGateGuard(Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>);
        impl HookGateGuard {
            fn close(&self) {
                *self.0 .0.lock().unwrap_or_else(|e| e.into_inner()) = false;
            }
            fn open(&self) {
                let (m, cv) = &*self.0;
                *m.lock().unwrap_or_else(|e| e.into_inner()) = true;
                cv.notify_all();
            }
        }
        impl Drop for HookGateGuard {
            fn drop(&mut self) {
                self.open();
            }
        }
        let usage = Arc::new(AtomicU64::new(7450 * MB));
        let hook_after = Arc::new(AtomicU64::new(7420 * MB));
        let gate = Arc::new((std::sync::Mutex::new(true), std::sync::Condvar::new()));
        let hook_after_clone = Arc::clone(&hook_after);
        let usage_hook = Arc::clone(&usage);
        let hook_gate_clone = Arc::clone(&gate);
        let _hook = set_test_local_reclaim_hook(move |_, _, _| {
            let (m, cv) = &*hook_gate_clone;
            let mut open = m.lock().unwrap_or_else(|e| e.into_inner());
            while !*open {
                open = cv.wait(open).unwrap_or_else(|e| e.into_inner());
            }
            let after = hook_after_clone.load(Ordering::Acquire);
            usage_hook.store(after, Ordering::Release);
            Some(after)
        });
        // Declared strictly AFTER `_hook` so unwinding opens the gate before `_hook` drops.
        let hook_gate = HookGateGuard(gate);
        let usage_q = Arc::clone(&usage);
        let _budget = set_test_local_budget(Some(7400 * MB), Some(Box::new(move || Some(usage_q.load(Ordering::Acquire)))));

        let done0 = test_local_reclaim_finished_count();
        placements::note_use(raw_a);
        wait_for_test_local_reclaim_finish(done0, Duration::from_secs(5));

        assert!(placements::is_remap_pending(raw_a), "refused remap_if_unmapped must leave A pending in placements");
        assert!(!placements::is_superseded(raw_a), "pending remap must not stay superseded");
        assert!(!placements::any_superseded(), "pending remap must keep per-draw table scan off");
        assert!(!PAGES.lock().unwrap()[&dev_key].as_ref().unwrap().targets[&raw_a].mapped);

        // Repeated uses at the same RECLAIM_OPEN_EPOCH must not retry or inflate attempts.
        for _ in 0..10 {
            placements::note_use(raw_a);
        }
        let line = local_budget_status_line(Some(local_seg(7420 * MB)), None).expect("status line");
        assert!(
            line.contains("refused remap 1 (1 attempts)"),
            "2 s line must count 1 target and 1 attempt (no retry storm): {line}"
        );

        // 2. Usage drops below budget and reclaim epoch advances -> next `note_use(A)` retries and maps A.
        usage.store(7000 * MB, Ordering::Release);
        reset_global_local_budget_for_test();
        let _ = test_local_budget_bump_reclaim_open_epoch();
        placements::note_use(raw_a);
        assert!(!placements::is_remap_pending(raw_a), "note_use retry under budget must clear pending state");
        assert!(PAGES.lock().unwrap()[&dev_key].as_ref().unwrap().targets[&raw_a].mapped, "A must now be mapped");

        // 3. Release B (so no older superseder remains), supersede A with C, clear A's pool back
        //    to empty, then release C while over budget with the worker gated until `released(C)`
        //    returns (deterministically testing the worker's `retry_pending_remaps` path with zero
        //    CACHE_TTL flake because the hook updates shared `usage` to 7000 MB too).
        placements::released(raw_b);
        let _ = placements::placed(raw_c, va_a + PAGE, (va_a + PAGE, va_a + 2 * PAGE), Backing::Pages(dev_key), Kind::Target, &desc);
        assert!(placements::is_superseded(raw_a));
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            p.unmap(&res_a, total);
            let _ = p.fence.SetEventOnCompletion(p.value, windows::Win32::Foundation::HANDLE::default());
            if let Some(t) = p.targets.get_mut(&raw_a) {
                t.used.clear();
                t.used_extra.clear();
                t.mapped = false;
            }
            p.pages.clear();
            p.extra_pages.clear();
            p.pools = PoolHeaps::new();
            p.pool = TilePool::new();
        }
        usage.store(7450 * MB, Ordering::Release);
        hook_after.store(7000 * MB, Ordering::Release);
        hook_gate.close();
        reset_global_local_budget_for_test();

        let done1 = test_local_reclaim_finished_count();
        placements::released(raw_c);
        assert!(placements::is_remap_pending(raw_a), "A must be pending before worker runs");
        hook_gate.open();
        wait_for_test_local_reclaim_finish(done1, Duration::from_secs(5));

        assert!(!placements::is_remap_pending(raw_a), "worker usage-dropped edge must retry pending remap");
        assert!(PAGES.lock().unwrap()[&dev_key].as_ref().unwrap().targets[&raw_a].mapped, "A must be remapped by worker");

        // Cleanup: remove placements and restore any previous device pages after draining mapping fence.
        placements::gone(raw_a);
        placements::gone(raw_b);
        placements::gone(raw_c);
        let removed = {
            let mut g = PAGES.lock().unwrap();
            match prev_pages {
                Some(prev) => g.insert(dev_key, prev).flatten(),
                None => g.remove(&dev_key).flatten(),
            }
        };
        if let Some(mut p) = removed {
            p.unmap(&res_a, total);
            let _ = p.fence.SetEventOnCompletion(p.value, windows::Win32::Foundation::HANDLE::default());
            drop(p);
        }
        drop((res_a, res_b, res_c));
    }
}

/// Hot `gpu_owned` (RT/DS/UAV) targets in `vram::remap_if_unmapped` must never be refused back to
/// NULL tiles solely due to soft `UCL_LOCAL_BUDGET`: they still wake `ucl-local-reclaim`
/// asynchronously, then allocate and map immediately.
#[test]
fn gpu_owned_remap_if_unmapped_never_refuses_under_local_budget() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let dev_key = dev.as_raw() as usize;

    unsafe {
        let Some(pages) = Pages::new(&dev) else {
            return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        };
        let mut r: Option<ID3D12Resource> = None;
        dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r)
            .expect("CreateReservedResource");
        let res = r.unwrap();
        let mut total = 0u32;
        dev.GetResourceTiling(&res, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
        assert!(total >= 2);
        let raw = res.as_raw() as usize;
        let va = 0x36_0000_0000usize;
        let span = total as usize * PAGE;

        let prev_pages = {
            let mut g = PAGES.lock().unwrap();
            let mut p = pages;
            p.targets.insert(
                raw,
                Target {
                    va,
                    console_bytes: Some(span as u64),
                    total,
                    mapped: false,
                    used: Vec::new(),
                    used_extra: Vec::new(),
                    levels: None,
                    texels: None,
                    recycle: None,
                    touch_mask: 0,
                    upload_skipped_while_unmapped: false,
                },
            );
            g.insert(dev_key, Some(p))
        };

        let _hook = set_test_local_reclaim_hook(|_, _, _| Some(7420 * MB));
        let _budget = set_test_local_budget(Some(7400 * MB), Some(Box::new(|| Some(7450 * MB))));
        let done0 = test_local_reclaim_finished_count();

        let outcome = remap_if_unmapped(&res);
        assert_eq!(
            outcome,
            RemapOutcome::Mapped,
            "gpu_owned RT/DS/UAV remap must never return RefusedBudget under soft UCL_LOCAL_BUDGET"
        );
        assert!(
            PAGES.lock().unwrap()[&dev_key].as_ref().unwrap().targets[&raw].mapped,
            "gpu_owned target must be mapped immediately"
        );
        wait_for_test_local_reclaim_finish(done0, Duration::from_secs(5));

        let removed = {
            let mut g = PAGES.lock().unwrap();
            match prev_pages {
                Some(prev) => g.insert(dev_key, prev).flatten(),
                None => g.remove(&dev_key).flatten(),
            }
        };
        if let Some(mut p) = removed {
            p.unmap(&res, total);
            let _ = p.fence.SetEventOnCompletion(p.value, windows::Win32::Foundation::HANDLE::default());
            drop(p);
        }
        drop(res);
    }
}

/// Review finding #5: deterministically exercise the Dekker `RECLAIM_OPEN_EPOCH` inline retry in
/// `placements::map_again` when `ucl-local-reclaim` finishes and bumps `RECLAIM_OPEN_EPOCH` while
/// `PENDING_REMAPS` is still 0 (so the worker cannot see the target and ONLY the inline retry maps it).
#[test]
fn placements_map_again_dekker_inline_retry_catches_worker_finishing_early() {
    const CHILD: &str = "UCL_TEST_CHILD_PLACEMENTS_DEKKER_INLINE_RETRY";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::vram::tests::local_budget::placements_map_again_dekker_inline_retry_catches_worker_finishing_early",
            CHILD,
            "placements::map_again Dekker inline retry (isolated child so REGISTRY cannot be poisoned)",
        );
        return;
    }

    use crate::hle::d3d12x::placements::{self, Backing, Kind};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        crate::gpu::recomp::runner::child_skip("no GPU");
    };
    let dev_key = dev.as_raw() as usize;

    unsafe {
        let Some(pages) = Pages::new(&dev) else {
            crate::gpu::recomp::runner::child_skip("tiled tier < 2");
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let make_res = || -> ID3D12Resource {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).expect("CreateReservedResource");
            r.unwrap()
        };
        let res_a = make_res();
        let res_b = make_res();
        let mut total = 0u32;
        dev.GetResourceTiling(&res_a, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
        let raw_a = res_a.as_raw() as usize;
        let raw_b = res_b.as_raw() as usize;
        let va_a = 0x35_0000_0000usize;
        let span_a = total as usize * PAGE;

        let prev_pages = {
            let mut g = PAGES.lock().unwrap();
            let mut p = pages;
            p.targets.insert(
                raw_a,
                Target {
                    va: va_a,
                    console_bytes: Some(span_a as u64),
                    total,
                    mapped: false,
                    used: Vec::new(),
                    used_extra: Vec::new(),
                    levels: None,
                    texels: None,
                    recycle: None,
                    touch_mask: 0,
                    upload_skipped_while_unmapped: false,
                },
            );
            g.insert(dev_key, Some(p))
        };

        let _ = placements::placed(raw_a, va_a, (va_a, va_a + span_a), Backing::Pages(dev_key), Kind::Target, &desc);
        let _ = placements::placed(raw_b, va_a + PAGE, (va_a + PAGE, va_a + 2 * PAGE), Backing::Pages(dev_key), Kind::Target, &desc);
        assert!(placements::is_superseded(raw_a));

        let usage = Arc::new(AtomicU64::new(7450 * MB));
        let usage_hook = Arc::clone(&usage);
        let _hook = set_test_local_reclaim_hook(move |_, _, _| {
            usage_hook.store(7000 * MB, Ordering::Release);
            Some(7000 * MB)
        });
        let usage_q = Arc::clone(&usage);
        let _budget = set_test_local_budget(Some(7400 * MB), Some(Box::new(move || Some(usage_q.load(Ordering::Acquire)))));

        let done0 = test_local_reclaim_finished_count();
        // Wait for `ucl-local-reclaim` to finish completely BEFORE `mark_remap_pending` runs:
        // worker sees `PENDING_REMAPS == 0` and exits; ONLY `map_again`'s Dekker inline retry can map A.
        placements::set_test_before_mark_remap_pending(move |o| {
            assert_eq!(o, raw_a);
            wait_for_test_local_reclaim_finish(done0, Duration::from_secs(5));
        });
        placements::released(raw_b);

        assert!(!placements::is_remap_pending(raw_a), "Dekker inline retry in map_again must clear pending state");
        assert!(PAGES.lock().unwrap()[&dev_key].as_ref().unwrap().targets[&raw_a].mapped, "Dekker inline retry must map A");

        placements::gone(raw_a);
        placements::gone(raw_b);
        let removed = {
            let mut g = PAGES.lock().unwrap();
            match prev_pages {
                Some(prev) => g.insert(dev_key, prev).flatten(),
                None => g.remove(&dev_key).flatten(),
            }
        };
        if let Some(mut p) = removed {
            p.unmap(&res_a, total);
            let _ = p.fence.SetEventOnCompletion(p.value, windows::Win32::Foundation::HANDLE::default());
            drop(p);
        }
        drop((res_a, res_b));
    }
}

/// Review finding #4: `title_textures::forget` queues `RefusedBudget` uncovered placed textures
/// instead of dropping `RemapOutcome::RefusedBudget`, and `ucl-local-reclaim`'s usage-dropped edge
/// retries them via `title_textures::retry_pending_remaps()`.
#[test]
fn title_textures_forget_refused_remap_retries_on_reclaim_edge() {
    const CHILD: &str = "UCL_TEST_CHILD_TITLE_TEX_REMAP_RETRY";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::vram::tests::local_budget::title_textures_forget_refused_remap_retries_on_reclaim_edge",
            CHILD,
            "title_textures::forget refused remap retries on ucl-local-reclaim edge",
        );
        return;
    }

    use crate::hle::d3d12x::title_textures;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        crate::gpu::recomp::runner::child_skip("no GPU");
    };
    let dev_key = dev.as_raw() as usize;

    unsafe {
        let Some(pages) = Pages::new(&dev) else {
            crate::gpu::recomp::runner::child_skip("tiled tier < 2");
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let mut desc_console = desc;
        desc_console.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        let desc_bytes: [u8; 0x38] = std::mem::transmute(desc_console);

        let make_res = || -> ID3D12Resource {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).expect("CreateReservedResource");
            r.unwrap()
        };
        let res_a = make_res();
        let res_b = make_res();
        let mut total = 0u32;
        dev.GetResourceTiling(&res_a, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
        assert!(total >= 2);
        let raw_a = res_a.as_raw() as usize;
        let raw_b = res_b.as_raw() as usize;
        let backing = vec![0u8; (total as usize + 4) * PAGE];
        let va_a = ((backing.as_ptr() as usize) + PAGE - 1) & !(PAGE - 1);
        let span_a = total as usize * PAGE;

        {
            let mut g = PAGES.lock().unwrap();
            let mut p = pages;
            for (raw, va, mapped) in [(raw_a, va_a, false), (raw_b, va_a + PAGE, true)] {
                p.targets.insert(
                    raw,
                    Target {
                        va,
                        console_bytes: Some(span_a as u64),
                        total,
                        mapped,
                        used: Vec::new(),
                        used_extra: Vec::new(),
                        levels: None,
                        texels: None,
                        recycle: None,
                        touch_mask: 0,
                        upload_skipped_while_unmapped: false,
                    },
                );
            }
            g.insert(dev_key, Some(p));
        }

        PLACED_TEXTURES.insert(raw_a, ());
        PLACED_TEXTURES.insert(raw_b, ());

        // Register A then overlapping different-range B so A is shadowed & marked `unmapped = true`.
        title_textures::register(dev.as_raw(), res_a.as_raw(), va_a, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register A");
        title_textures::register(dev.as_raw(), res_b.as_raw(), va_a + PAGE, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register B");
        // Ensure A's target has no mapped/held tiles so `remap_if_unmapped` hits `alloc_pool_heap`.
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            p.held_unmaps.clear();
            if let Some(t) = p.targets.get_mut(&raw_a) {
                t.mapped = false;
            }
        }

        let usage = Arc::new(AtomicU64::new(7450 * MB));
        let hook_after = Arc::new(AtomicU64::new(7420 * MB));
        let usage_hook = Arc::clone(&usage);
        let hook_after_clone = Arc::clone(&hook_after);
        let _hook = set_test_local_reclaim_hook(move |_, _, _| {
            let after = hook_after_clone.load(Ordering::Acquire);
            usage_hook.store(after, Ordering::Release);
            Some(after)
        });
        let usage_q = Arc::clone(&usage);
        let _budget = set_test_local_budget(Some(7400 * MB), Some(Box::new(move || Some(usage_q.load(Ordering::Acquire)))));

        // 1. Over budget -> `title_textures::forget(B)` uncovers A, gets RefusedBudget, queues A pending.
        let done0 = test_local_reclaim_finished_count();
        let _ = title_textures::forget(raw_b);
        wait_for_test_local_reclaim_finish(done0, Duration::from_secs(5));
        assert!(
            title_textures::is_remap_pending_for_test(raw_a),
            "title_textures::forget must keep RefusedBudget texture pending for retry"
        );
        assert!(!PAGES.lock().unwrap()[&dev_key].as_ref().unwrap().targets[&raw_a].mapped);
        assert!(
            title_textures::pending_upload_count_for_test() > 0,
            "uncovered CPU-backed texture starts pending before refresh skips it"
        );
        let refresh_queue = PAGES.lock().unwrap()[&dev_key].as_ref().unwrap().queue.clone();
        let _ = title_textures::refresh(refresh_queue.as_raw());
        assert_eq!(
            title_textures::pending_upload_count_for_test(),
            0,
            "refresh_passes skipping e.unmapped must clear e.pending and PENDING"
        );
        let line = local_budget_status_line(Some(local_seg(7420 * MB)), None).expect("status line");
        assert!(line.contains("refused remap 1 (1 attempts)"), "got: {line}");

        // 2. Trigger `ucl-local-reclaim` usage-dropped edge -> worker retries A via
        //    `title_textures::retry_pending_remaps()`.
        usage.store(7450 * MB, Ordering::Release);
        hook_after.store(7000 * MB, Ordering::Release);
        reset_global_local_budget_for_test();
        let done1 = test_local_reclaim_finished_count();
        let alloc = alloc_pool_heap(&dev, 256);
        assert!(matches!(alloc, PoolHeapAlloc::RefusedBudget));
        wait_for_test_local_reclaim_finish(done1, Duration::from_secs(5));

        assert!(
            !title_textures::is_remap_pending_for_test(raw_a),
            "worker usage-dropped edge must retry pending title_textures remap"
        );
        assert!(PAGES.lock().unwrap()[&dev_key].as_ref().unwrap().targets[&raw_a].mapped);
        assert!(
            title_textures::pending_upload_count_for_test() > 0,
            "successful retry_pending_remaps must re-mark CPU-backed texture pending for upload"
        );

        // 3. Post-remap race with `retire_overlapping`: if a texture is retired while
        //    `retry_pending_remaps` has unlocked `TEXTURES` to run `remap_if_unmapped`,
        //    `retry_pending_remaps` must detect the stale generation and unmap it back out.
        let res_b2 = make_res();
        let raw_b2 = res_b2.as_raw() as usize;
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            p.targets.insert(
                raw_b2,
                Target {
                    va: va_a + PAGE,
                    console_bytes: Some(span_a as u64),
                    total,
                    mapped: true,
                    used: Vec::new(),
                    used_extra: Vec::new(),
                    levels: None,
                    texels: None,
                    recycle: None,
                    touch_mask: 0,
                    upload_skipped_while_unmapped: false,
                },
            );
        }
        PLACED_TEXTURES.insert(raw_b2, ());
        title_textures::register(dev.as_raw(), res_b2.as_raw(), va_a + PAGE, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register B2");
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            p.unmap(&res_a, total);
            let _ = p.fence.SetEventOnCompletion(p.value, windows::Win32::Foundation::HANDLE::default());
            p.held_unmaps.clear();
            if let Some(t) = p.targets.get_mut(&raw_a) {
                t.used.clear();
                t.used_extra.clear();
                t.mapped = false;
            }
            p.pages.clear();
            p.extra_pages.clear();
            p.pools = PoolHeaps::new();
            p.pool = TilePool::new();
        }
        usage.store(7450 * MB, Ordering::Release);
        hook_after.store(7420 * MB, Ordering::Release);
        reset_global_local_budget_for_test();
        let done2 = test_local_reclaim_finished_count();
        let _ = title_textures::forget(raw_b2);
        wait_for_test_local_reclaim_finish(done2, Duration::from_secs(5));
        assert!(title_textures::is_remap_pending_for_test(raw_a));

        usage.store(7000 * MB, Ordering::Release);
        reset_global_local_budget_for_test();
        title_textures::set_test_after_pending_remap(move |raw| {
            assert_eq!(raw, raw_a);
            title_textures::retire_overlapping(va_a, span_a);
        });
        title_textures::retry_pending_remaps();
        assert!(!title_textures::is_remap_pending_for_test(raw_a));
        assert!(
            !PAGES.lock().unwrap()[&dev_key].as_ref().unwrap().targets[&raw_a].mapped,
            "retry_pending_remaps must unmap texture retired while remap_if_unmapped was in flight"
        );

        // 3b. Same post-remap race inside `title_textures::forget()` itself (budget open):
        //     retire the uncovered texture right BEFORE `remap_if_unmapped` runs (so retire's own
        //     unmap is a no-op while `res_e` is still unmapped, then `forget()` maps `res_e` and
        //     only `forget()`'s post-remap generation recheck unmaps it back out).
        let res_e = make_res();
        let res_f = make_res();
        let raw_e = res_e.as_raw() as usize;
        let raw_f = res_f.as_raw() as usize;
        let backing_ef = vec![0u8; (total as usize + 4) * PAGE];
        let va_e = ((backing_ef.as_ptr() as usize) + PAGE - 1) & !(PAGE - 1);
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            for (raw, va, mapped) in [(raw_e, va_e, false), (raw_f, va_e + PAGE, true)] {
                p.targets.insert(
                    raw,
                    Target {
                        va,
                        console_bytes: Some(span_a as u64),
                        total,
                        mapped,
                        used: Vec::new(),
                        used_extra: Vec::new(),
                        levels: None,
                        texels: None,
                        recycle: None,
                        touch_mask: 0,
                        upload_skipped_while_unmapped: false,
                    },
                );
            }
        }
        PLACED_TEXTURES.insert(raw_e, ());
        PLACED_TEXTURES.insert(raw_f, ());
        title_textures::register(dev.as_raw(), res_e.as_raw(), va_e, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register E");
        title_textures::register(dev.as_raw(), res_f.as_raw(), va_e + PAGE, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register F");
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            p.held_unmaps.clear();
            if let Some(t) = p.targets.get_mut(&raw_e) {
                t.mapped = false;
            }
        }
        usage.store(7000 * MB, Ordering::Release);
        reset_global_local_budget_for_test();
        title_textures::set_test_before_forget_remap(move |raw| {
            assert_eq!(raw, raw_e);
            title_textures::retire_overlapping(va_e, span_a);
        });
        let _ = title_textures::forget(raw_f);
        assert!(
            !PAGES.lock().unwrap()[&dev_key].as_ref().unwrap().targets[&raw_e].mapped,
            "forget() must unmap texture retired while its remap_if_unmapped was in flight"
        );

        // 4. `res_release` lifetime gate (`lock_pending_remap_lifetime` /
        //    `forget_pending_remap_locked`):
        //    4a. Without `STREAM_RECHECK` held, holding `PENDING_REMAPS` must block `res_release`
        //        STRICTLY BEFORE the COM refcount is decremented (verified via unhooked AddRef/Release).
        //    4b. On final release with `STREAM_RECHECK` held, `forget_pending_remap_locked` must
        //        clear `PENDING_REMAPS` before `title_textures::forget` can run.
        let res_c = make_res();
        let res_d = make_res();
        let raw_c = res_c.as_raw() as usize;
        let raw_d = res_d.as_raw() as usize;
        crate::hle::d3d12x::real::adopt(res_c.as_raw(), crate::hle::d3d12x::real::Kind::Resource);
        let backing_cd = vec![0u8; (total as usize + 4) * PAGE];
        let va_c = ((backing_cd.as_ptr() as usize) + PAGE - 1) & !(PAGE - 1);
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            p.pages.clear();
            p.extra_pages.clear();
            p.pools = PoolHeaps::new();
            p.pool = TilePool::new();
            for (raw, va, mapped) in [(raw_c, va_c, false), (raw_d, va_c + PAGE, true)] {
                p.targets.insert(
                    raw,
                    Target {
                        va,
                        console_bytes: Some(span_a as u64),
                        total,
                        mapped,
                        used: Vec::new(),
                        used_extra: Vec::new(),
                        levels: None,
                        texels: None,
                        recycle: None,
                        touch_mask: 0,
                        upload_skipped_while_unmapped: false,
                    },
                );
            }
        }
        PLACED_TEXTURES.insert(raw_c, ());
        PLACED_TEXTURES.insert(raw_d, ());
        title_textures::register(dev.as_raw(), res_c.as_raw(), va_c, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register C");
        title_textures::register(dev.as_raw(), res_d.as_raw(), va_c + PAGE, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register D");
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            p.held_unmaps.clear();
            if let Some(t) = p.targets.get_mut(&raw_c) {
                t.mapped = false;
            }
        }
        usage.store(7450 * MB, Ordering::Release);
        hook_after.store(7420 * MB, Ordering::Release);
        reset_global_local_budget_for_test();
        let done3 = test_local_reclaim_finished_count();
        let _ = title_textures::forget(raw_d);
        wait_for_test_local_reclaim_finish(done3, Duration::from_secs(5));
        assert!(title_textures::is_remap_pending_for_test(raw_c));

        // 4a. Hold an extra strong ref (`refcount == 2`) + ONLY `PENDING_REMAPS` (NO `STREAM_RECHECK`).
        //     Wait on `set_test_res_release_before_pending_gate` so we know `releaser1` is already
        //     inside `res_release` at `lock_pending_remap_lifetime` before checking non-completion
        //     and probing raw refcount `(3, 2)`.
        let extra_c = res_c.clone();
        let (at_gate1_tx, at_gate1_rx) = std::sync::mpsc::channel();
        let (done1_tx, done1_rx) = std::sync::mpsc::channel();
        let raw_c_ptr1 = res_c.into_raw() as usize;
        let pending_guard = title_textures::lock_pending_remaps_for_test();
        let releaser1 = std::thread::spawn(move || {
            crate::hle::d3d12x::real::set_test_res_release_before_pending_gate(move |raw| {
                assert_eq!(raw, raw_c_ptr1);
                let _ = at_gate1_tx.send(());
            });
            drop(ID3D12Resource::from_raw(raw_c_ptr1 as *mut std::ffi::c_void));
            let _ = done1_tx.send(());
        });
        at_gate1_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("releaser1 reached res_release pending gate");
        assert!(
            done1_rx.recv_timeout(Duration::from_millis(80)).is_err(),
            "lock_pending_remap_lifetime must serialize res_release without STREAM_RECHECK held"
        );
        // Probe raw refcount via unhooked COM AddRef/Release: must still be 2 (AddRef->3, Release->2),
        // proving `lock_pending_remap_lifetime` ran strictly BEFORE the refcount decrement.
        let orig_add: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 =
            std::mem::transmute(crate::hle::d3d12x::real::orig_fn(raw_c as *mut std::ffi::c_void, 1));
        let orig_rel: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 =
            std::mem::transmute(crate::hle::d3d12x::real::orig_fn(raw_c as *mut std::ffi::c_void, 2));
        let probed_add = orig_add(raw_c as *mut std::ffi::c_void);
        let probed_rel = orig_rel(raw_c as *mut std::ffi::c_void);
        assert_eq!(
            (probed_add, probed_rel),
            (3, 2),
            "lock_pending_remap_lifetime must run BEFORE res_release decrements COM refcount"
        );
        drop(pending_guard);
        done1_rx.recv_timeout(Duration::from_secs(5)).expect("releaser1 finished");
        releaser1.join().unwrap();

        // 4b. Final release (`extra_c`, refcount 1 -> 0) with `STREAM_RECHECK` held:
        //     `forget_pending_remap_locked` must clear `PENDING_REMAPS` before `title_textures::forget`.
        let (done2_tx, done2_rx) = std::sync::mpsc::channel();
        let raw_c_ptr2 = extra_c.into_raw() as usize;
        let stream_guard = title_textures::lock_stream_recheck_for_test();
        let releaser2 = std::thread::spawn(move || {
            drop(ID3D12Resource::from_raw(raw_c_ptr2 as *mut std::ffi::c_void));
            let _ = done2_tx.send(());
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while title_textures::has_pending_remaps() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            !title_textures::has_pending_remaps(),
            "forget_pending_remap_locked must clear PENDING_REMAPS before title_textures::forget runs"
        );
        drop(stream_guard);
        done2_rx.recv_timeout(Duration::from_secs(5)).expect("releaser2 finished");
        releaser2.join().unwrap();

        // 4c. Buffer skip (review round-4 item B) + non-pending texture unconditional gate (item C):
        //     - Adopted BUFFER `Release` must NOT acquire `PENDING_REMAPS` while locked.
        //     - Adopted TEXTURE that is NOT pending (`PENDING_REMAPS` empty!) with refcount 2 must
        //       still block at `lock_pending_remap_lifetime`; if inserted concurrently before the
        //       lock releases and logical zero is reached, the entry must be gone before `forget()`.
        assert!(!title_textures::has_pending_remaps(), "PENDING_REMAPS must be empty before 4c");
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: PAGE as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let mut buf_opt: Option<ID3D12Resource> = None;
        dev.CreateReservedResource(&buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buf_opt)
            .expect("CreateReservedResource buffer");
        let buf_res = buf_opt.unwrap();
        crate::hle::d3d12x::real::adopt(buf_res.as_raw(), crate::hle::d3d12x::real::Kind::Resource);
        let buf_raw = buf_res.into_raw() as usize;
        {
            let _pending_guard = title_textures::lock_pending_remaps_for_test();
            let (buf_done_tx, buf_done_rx) = std::sync::mpsc::channel();
            let buf_thread = std::thread::spawn(move || {
                drop(ID3D12Resource::from_raw(buf_raw as *mut std::ffi::c_void));
                let _ = buf_done_tx.send(());
            });
            buf_done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("adopted buffer Release must skip PENDING_REMAPS lock");
            buf_thread.join().unwrap();
        }

        let res_g = make_res();
        let raw_g = res_g.as_raw() as usize;
        crate::hle::d3d12x::real::adopt(res_g.as_raw(), crate::hle::d3d12x::real::Kind::Resource);
        let extra_g = res_g.clone();
        let (before_g_tx, before_g_rx) = std::sync::mpsc::channel();
        let (after_g_tx, after_g_rx) = std::sync::mpsc::channel();
        let (done_g_tx, done_g_rx) = std::sync::mpsc::channel();
        let raw_g_ptr = res_g.into_raw() as usize;
        let mut pending_guard_g = title_textures::lock_pending_remaps_for_test();
        let releaser_g = std::thread::spawn(move || {
            crate::hle::d3d12x::real::set_test_res_release_before_pending_gate(move |raw| {
                assert_eq!(raw, raw_g_ptr);
                let _ = before_g_tx.send(());
            });
            crate::hle::d3d12x::real::set_test_res_release_after_pending_gate(move |raw| {
                assert_eq!(raw, raw_g_ptr);
                let _ = after_g_tx.send(());
            });
            drop(ID3D12Resource::from_raw(raw_g_ptr as *mut std::ffi::c_void));
            let _ = done_g_tx.send(());
        });
        before_g_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("releaser_g reached res_release pending gate");
        assert!(
            after_g_rx.recv_timeout(Duration::from_millis(80)).is_err(),
            "non-pending texture Release must still acquire PENDING_REMAPS when LEN == 0"
        );
        let g_add: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 =
            std::mem::transmute(crate::hle::d3d12x::real::orig_fn(raw_g as *mut std::ffi::c_void, 1));
        let g_rel: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 =
            std::mem::transmute(crate::hle::d3d12x::real::orig_fn(raw_g as *mut std::ffi::c_void, 2));
        assert_eq!((g_add(raw_g as *mut std::ffi::c_void), g_rel(raw_g as *mut std::ffi::c_void)), (3, 2));
        // Simulate another thread inserting `raw_g` into `PENDING_REMAPS` and dropping the second
        // strong ref so `releaser_g` now hits logical zero while `STREAM_RECHECK` blocks `forget()`.
        title_textures::insert_pending_remap_locked_for_test(&mut pending_guard_g, raw_g, 999);
        let extra_g_raw = extra_g.into_raw();
        let after_extra = g_rel(extra_g_raw);
        assert_eq!(after_extra, 1, "dropping extra_g leaves releaser_g as the final logical zero");
        let stream_guard_g = title_textures::lock_stream_recheck_for_test();
        drop(pending_guard_g);
        after_g_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("releaser_g acquired PENDING_REMAPS");
        let deadline_g = Instant::now() + Duration::from_secs(2);
        while title_textures::has_pending_remaps() && Instant::now() < deadline_g {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            !title_textures::is_remap_pending_for_test(raw_g) && !title_textures::has_pending_remaps(),
            "entry inserted concurrently while non-pending texture waited on gate must be cleared at logical zero"
        );
        drop(stream_guard_g);
        done_g_rx.recv_timeout(Duration::from_secs(5)).expect("releaser_g finished");
        releaser_g.join().unwrap();

        // 4d. `queue_pending_remaps_and_validate` (review round-4 item C): if the uncovered texture
        //     is forgotten right BEFORE `queue_pending_remaps_and_validate`, post-insert validation
        //     must remove it instead of leaving a dangling entry in `PENDING_REMAPS`.
        let res_q1 = make_res();
        let res_q2 = make_res();
        let (raw_q1, raw_q2) = (res_q1.as_raw() as usize, res_q2.as_raw() as usize);
        let backing_q = vec![0u8; (total as usize + 4) * PAGE];
        let va_q = ((backing_q.as_ptr() as usize) + PAGE - 1) & !(PAGE - 1);
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            for (raw, va, mapped) in [(raw_q1, va_q, false), (raw_q2, va_q + PAGE, true)] {
                p.targets.insert(
                    raw,
                    Target {
                        va,
                        console_bytes: Some(span_a as u64),
                        total,
                        mapped,
                        used: Vec::new(),
                        used_extra: Vec::new(),
                        levels: None,
                        texels: None,
                        recycle: None,
                        touch_mask: 0,
                        upload_skipped_while_unmapped: false,
                    },
                );
            }
        }
        PLACED_TEXTURES.insert(raw_q1, ());
        PLACED_TEXTURES.insert(raw_q2, ());
        title_textures::register(dev.as_raw(), res_q1.as_raw(), va_q, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register Q1");
        title_textures::register(dev.as_raw(), res_q2.as_raw(), va_q + PAGE, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register Q2");
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            p.held_unmaps.clear();
            if let Some(t) = p.targets.get_mut(&raw_q1) {
                t.mapped = false;
            }
        }
        usage.store(7450 * MB, Ordering::Release);
        hook_after.store(7420 * MB, Ordering::Release);
        reset_global_local_budget_for_test();
        title_textures::set_test_before_queue_pending_remaps(move |entries| {
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].0, raw_q1);
            let _ = title_textures::forget(raw_q1);
        });
        let done_q = test_local_reclaim_finished_count();
        let _ = title_textures::forget(raw_q2);
        wait_for_test_local_reclaim_finish(done_q, Duration::from_secs(5));
        assert!(
            !title_textures::is_remap_pending_for_test(raw_q1) && !title_textures::has_pending_remaps(),
            "queue_pending_remaps_and_validate must remove entries forgotten before insert"
        );

        // 4e. `forget()` removal order (review round-4 item C): `forget(raw_o1)` must remove from
        //     `PENDING_REMAPS` strictly AFTER removing from `TEXTURES` so a concurrent
        //     `queue_pending_remaps_and_validate` landing just before `TEXTURES.lock()` cannot
        //     survive `forget()`.
        let res_o1 = make_res();
        let res_o2 = make_res();
        let (raw_o1, raw_o2) = (res_o1.as_raw() as usize, res_o2.as_raw() as usize);
        let backing_o = vec![0u8; (total as usize + 4) * PAGE];
        let va_o = ((backing_o.as_ptr() as usize) + PAGE - 1) & !(PAGE - 1);
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            for (raw, va, mapped) in [(raw_o1, va_o, false), (raw_o2, va_o + PAGE, true)] {
                p.targets.insert(
                    raw,
                    Target {
                        va,
                        console_bytes: Some(span_a as u64),
                        total,
                        mapped,
                        used: Vec::new(),
                        used_extra: Vec::new(),
                        levels: None,
                        texels: None,
                        recycle: None,
                        touch_mask: 0,
                        upload_skipped_while_unmapped: false,
                    },
                );
            }
        }
        PLACED_TEXTURES.insert(raw_o1, ());
        PLACED_TEXTURES.insert(raw_o2, ());
        title_textures::register(dev.as_raw(), res_o1.as_raw(), va_o, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register O1");
        title_textures::register(dev.as_raw(), res_o2.as_raw(), va_o + PAGE, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register O2");
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            p.held_unmaps.clear();
            if let Some(t) = p.targets.get_mut(&raw_o1) {
                t.mapped = false;
            }
        }
        usage.store(7450 * MB, Ordering::Release);
        hook_after.store(7420 * MB, Ordering::Release);
        reset_global_local_budget_for_test();
        let done_o = test_local_reclaim_finished_count();
        let _ = title_textures::forget(raw_o2);
        wait_for_test_local_reclaim_finish(done_o, Duration::from_secs(5));
        let pgen_o1 = title_textures::pending_remap_gen_for_test(raw_o1).expect("O1 active");
        assert!(pgen_o1 != 0);
        // Simulate `res_release`'s `forget_pending_remap_locked` already having cleared `raw_o1`,
        // then another thread re-inserts & validates `(raw_o1, pgen_o1)` right before `TEXTURES.lock()`.
        title_textures::remove_pending_remap_for_test(raw_o1);
        assert!(!title_textures::is_remap_pending_for_test(raw_o1));
        title_textures::set_test_before_forget_textures_lock(move |raw| {
            assert_eq!(raw, raw_o1);
            title_textures::queue_pending_remaps_and_validate_for_test(&[(raw_o1, pgen_o1)]);
            assert!(
                title_textures::is_remap_pending_for_test(raw_o1),
                "entry must validate as live while still in TEXTURES"
            );
        });
        let _ = title_textures::forget(raw_o1);
        assert!(
            !title_textures::is_remap_pending_for_test(raw_o1) && !title_textures::has_pending_remaps(),
            "forget() must remove PENDING_REMAPS strictly AFTER TEXTURES removal"
        );

        // 4f. Stale-only pruning (review round-4 item B): shadowing queues the old `pgen`, a fresh
        //     shadow -> uncover -> refuse-again gets a newer `pgen` that pruning must NOT drop, and
        //     retiring queues the newer `pgen` which pruning removes cleanly.
        let res_p1 = make_res();
        let res_p2 = make_res();
        let res_p3 = make_res();
        let (raw_p1, raw_p2, raw_p3) = (res_p1.as_raw() as usize, res_p2.as_raw() as usize, res_p3.as_raw() as usize);
        let backing_p = vec![0u8; (total as usize + 4) * PAGE];
        let va_p = ((backing_p.as_ptr() as usize) + PAGE - 1) & !(PAGE - 1);
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            for (raw, va, mapped) in [(raw_p1, va_p, false), (raw_p2, va_p + PAGE, true), (raw_p3, va_p + PAGE, true)] {
                p.targets.insert(
                    raw,
                    Target {
                        va,
                        console_bytes: Some(span_a as u64),
                        total,
                        mapped,
                        used: Vec::new(),
                        used_extra: Vec::new(),
                        levels: None,
                        texels: None,
                        recycle: None,
                        touch_mask: 0,
                        upload_skipped_while_unmapped: false,
                    },
                );
            }
        }
        PLACED_TEXTURES.insert(raw_p1, ());
        PLACED_TEXTURES.insert(raw_p2, ());
        PLACED_TEXTURES.insert(raw_p3, ());
        title_textures::register(dev.as_raw(), res_p1.as_raw(), va_p, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register P1");
        title_textures::register(dev.as_raw(), res_p2.as_raw(), va_p + PAGE, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register P2");
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            p.held_unmaps.clear();
            if let Some(t) = p.targets.get_mut(&raw_p1) {
                t.mapped = false;
            }
        }
        title_textures::prune_stale_pending_remaps();
        assert_eq!(title_textures::stale_pending_remaps_len_for_test(), 0);
        usage.store(7450 * MB, Ordering::Release);
        hook_after.store(7420 * MB, Ordering::Release);
        reset_global_local_budget_for_test();
        let done_p1 = test_local_reclaim_finished_count();
        let _ = title_textures::forget(raw_p2);
        wait_for_test_local_reclaim_finish(done_p1, Duration::from_secs(5));
        let pgen_p1_first = title_textures::pending_remap_gen_for_test(raw_p1).expect("P1 active");
        assert!(title_textures::is_remap_pending_for_test(raw_p1));

        // Shadow P1 with P3 -> old `pgen_p1_first` queued as stale.
        title_textures::register(dev.as_raw(), res_p3.as_raw(), va_p + PAGE, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register P3");
        assert!(title_textures::stale_pending_remaps_len_for_test() > 0);
        // Uncover P1 again while over budget -> refuses again with `pgen_p1_second > pgen_p1_first`.
        reset_global_local_budget_for_test();
        let done_p2 = test_local_reclaim_finished_count();
        let _ = title_textures::forget(raw_p3);
        wait_for_test_local_reclaim_finish(done_p2, Duration::from_secs(5));
        let pgen_p1_second = title_textures::pending_remap_gen_for_test(raw_p1).expect("P1 active again");
        assert!(pgen_p1_second > pgen_p1_first);
        // Pruning the stale `pgen_p1_first` must NOT drop the newer live `pgen_p1_second`!
        title_textures::prune_stale_pending_remaps();
        assert_eq!(title_textures::stale_pending_remaps_len_for_test(), 0);
        assert!(
            title_textures::is_remap_pending_for_test(raw_p1),
            "stale-generation prune must not remove a newer pending_remap_gen for the same texture"
        );
        // Retiring P1 queues `pgen_p1_second` as stale, and pruning removes it cleanly.
        title_textures::retire_overlapping(va_p, span_a);
        assert!(title_textures::stale_pending_remaps_len_for_test() > 0);
        title_textures::prune_stale_pending_remaps();
        assert_eq!(title_textures::stale_pending_remaps_len_for_test(), 0);
        assert!(
            !title_textures::is_remap_pending_for_test(raw_p1),
            "stale-generation prune must remove retired pending_remap entry"
        );

        // 4g. Review round-5 item F: if Z shadows R and `forget(Z)` uncovers R at the SAME
        //     `generation` while `retry_pending_remaps` step 3 is in flight (clearing `R`'s
        //     `pending_remap_gen`), step 4 must STILL accept on `e.generation == gen` and must NOT
        //     unmap `R` back out.
        let res_r = make_res();
        let res_r_over = make_res();
        let res_z = make_res();
        let (raw_r, raw_r_over, raw_z) = (
            res_r.as_raw() as usize,
            res_r_over.as_raw() as usize,
            res_z.as_raw() as usize,
        );
        let backing_rz = vec![0u8; (total as usize + 4) * PAGE];
        let va_rz = ((backing_rz.as_ptr() as usize) + PAGE - 1) & !(PAGE - 1);
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            for (raw, va, mapped) in [
                (raw_r, va_rz, false),
                (raw_r_over, va_rz + PAGE, true),
                (raw_z, va_rz + PAGE, true),
            ] {
                p.targets.insert(
                    raw,
                    Target {
                        va,
                        console_bytes: Some(span_a as u64),
                        total,
                        mapped,
                        used: Vec::new(),
                        used_extra: Vec::new(),
                        levels: None,
                        texels: None,
                        recycle: None,
                        touch_mask: 0,
                        upload_skipped_while_unmapped: false,
                    },
                );
            }
        }
        PLACED_TEXTURES.insert(raw_r, ());
        PLACED_TEXTURES.insert(raw_r_over, ());
        PLACED_TEXTURES.insert(raw_z, ());
        title_textures::register(dev.as_raw(), res_r.as_raw(), va_rz, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register R");
        title_textures::register(dev.as_raw(), res_r_over.as_raw(), va_rz + PAGE, &desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register R_over");
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            p.held_unmaps.clear();
            if let Some(t) = p.targets.get_mut(&raw_r) {
                t.mapped = false;
            }
        }
        usage.store(7450 * MB, Ordering::Release);
        hook_after.store(7420 * MB, Ordering::Release);
        reset_global_local_budget_for_test();
        let done_rz = test_local_reclaim_finished_count();
        let _ = title_textures::forget(raw_r_over);
        wait_for_test_local_reclaim_finish(done_rz, Duration::from_secs(5));
        assert!(title_textures::is_remap_pending_for_test(raw_r));

        usage.store(7000 * MB, Ordering::Release);
        reset_global_local_budget_for_test();
        let dev_raw_z = dev.as_raw() as usize;
        let desc_bytes_z = desc_bytes;
        title_textures::set_test_after_pending_remap(move |raw| {
            assert_eq!(raw, raw_r);
            title_textures::register(
                dev_raw_z as *mut std::ffi::c_void,
                raw_z as *mut std::ffi::c_void,
                va_rz + PAGE,
                &desc_bytes_z,
                D3D12_RESOURCE_STATE_COMMON,
            )
            .expect("register Z over R");
            let _ = title_textures::forget(raw_z);
        });
        title_textures::retry_pending_remaps();
        assert!(
            PAGES.lock().unwrap()[&dev_key].as_ref().unwrap().targets[&raw_r].mapped,
            "retry_pending_remaps step 4 must keep R mapped after shadow+uncover at same generation"
        );
        assert_eq!(
            title_textures::is_unmapped_for_test(raw_r),
            Some(false),
            "R must remain active with unmapped == false after shadow+uncover during retry"
        );
        let _ = title_textures::forget(raw_r);

        let _ = title_textures::forget(raw_a);
        let _ = title_textures::forget(raw_e);
        if let Some(mut p) = PAGES.lock().unwrap().remove(&dev_key).flatten() {
            p.unmap(&res_a, total);
            p.unmap(&res_e, total);
            p.unmap(&res_r, total);
            let _ = p.fence.SetEventOnCompletion(p.value, windows::Win32::Foundation::HANDLE::default());
            drop(p);
        }
        drop((res_a, res_b, res_b2, res_d, res_e, res_f, res_q1, res_q2, res_o1, res_o2, res_p1, res_p2, res_p3, res_r, res_r_over, res_z, refresh_queue, backing, backing_cd, backing_ef, backing_q, backing_o, backing_p, backing_rz));
    }
}

/// Review round-2 item #1: when a budget refusal leaves a live target (`placements`) and an
/// uncovered sampled texture (`title_textures`) pending AND the triggered reclaim ends STILL OVER
/// BUDGET (`RECLAIM_OPEN_EPOCH` unchanged), a later drop in local usage with ZERO new refusals /
/// `note_use` / `alloc_pool_heap` calls must still recover both entries via `ucl-local-reclaim`'s
/// periodic timer poll.
#[test]
fn pending_remaps_recover_via_worker_timer_without_new_refusal() {
    const CHILD: &str = "UCL_TEST_CHILD_LOCAL_BUDGET_TIMER_RECOVERY";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::vram::tests::local_budget::pending_remaps_recover_via_worker_timer_without_new_refusal",
            CHILD,
            "pending remaps recover via ucl-local-reclaim timer poll without any new refusal",
        );
        return;
    }

    use crate::hle::d3d12x::{placements::{self, Backing, Kind}, title_textures};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        crate::gpu::recomp::runner::child_skip("no GPU");
    };
    let dev_key = dev.as_raw() as usize;

    unsafe {
        let Some(pages) = Pages::new(&dev) else {
            crate::gpu::recomp::runner::child_skip("tiled tier < 2");
        };
        let rt_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let srv_desc = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..rt_desc };
        let mut srv_console = srv_desc;
        srv_console.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        let srv_desc_bytes: [u8; 0x38] = std::mem::transmute(srv_console);

        let make_res = |d: &D3D12_RESOURCE_DESC| -> ID3D12Resource {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(d, D3D12_RESOURCE_STATE_COMMON, None, &mut r).expect("CreateReservedResource");
            r.unwrap()
        };
        let rt_a = make_res(&rt_desc);
        let rt_b = make_res(&rt_desc);
        let srv_a = make_res(&srv_desc);
        let srv_b = make_res(&srv_desc);
        let mut total = 0u32;
        dev.GetResourceTiling(&rt_a, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
        assert!(total >= 2);
        let span = total as usize * PAGE;
        let va_rt = 0x36_0000_0000usize;
        let backing = vec![0u8; (total as usize + 4) * PAGE];
        let va_srv = ((backing.as_ptr() as usize) + PAGE - 1) & !(PAGE - 1);
        let (raw_rt_a, raw_rt_b) = (rt_a.as_raw() as usize, rt_b.as_raw() as usize);
        let (raw_srv_a, raw_srv_b) = (srv_a.as_raw() as usize, srv_b.as_raw() as usize);

        {
            let mut g = PAGES.lock().unwrap();
            let mut p = pages;
            for (raw, va, mapped) in [
                (raw_rt_a, va_rt, false),
                (raw_srv_a, va_srv, false),
                (raw_srv_b, va_srv + PAGE, true),
            ] {
                p.targets.insert(
                    raw,
                    Target {
                        va,
                        console_bytes: Some(span as u64),
                        total,
                        mapped,
                        used: Vec::new(),
                        used_extra: Vec::new(),
                        levels: None,
                        texels: None,
                        recycle: None,
                        touch_mask: 0,
                        upload_skipped_while_unmapped: false,
                    },
                );
            }
            g.insert(dev_key, Some(p));
        }
        PLACED_TEXTURES.insert(raw_srv_a, ());
        PLACED_TEXTURES.insert(raw_srv_b, ());

        let _ = placements::placed(raw_rt_a, va_rt, (va_rt, va_rt + span), Backing::Pages(dev_key), Kind::Target, &rt_desc);
        let _ = placements::placed(raw_rt_b, va_rt + PAGE, (va_rt + PAGE, va_rt + 2 * PAGE), Backing::Pages(dev_key), Kind::Target, &rt_desc);
        title_textures::register(dev.as_raw(), srv_a.as_raw(), va_srv, &srv_desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register srv_a");
        title_textures::register(dev.as_raw(), srv_b.as_raw(), va_srv + PAGE, &srv_desc_bytes, D3D12_RESOURCE_STATE_COMMON)
            .expect("register srv_b");
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            p.held_unmaps.clear();
            if let Some(t) = p.targets.get_mut(&raw_srv_a) {
                t.mapped = false;
            }
        }

        let usage = Arc::new(AtomicU64::new(7450 * MB));
        let usage_reclaim = Arc::clone(&usage);
        let _reclaim_hook = set_test_local_reclaim_hook(move |_, _, _| {
            // Reclaim finishes STILL OVER BUDGET -> does NOT bump RECLAIM_OPEN_EPOCH!
            usage_reclaim.store(7420 * MB, Ordering::Release);
            Some(7420 * MB)
        });
        let usage_poll = Arc::clone(&usage);
        let _poll_guard = set_test_local_poll_usage(20, move || Some(usage_poll.load(Ordering::Acquire)));
        let usage_q = Arc::clone(&usage);
        let _budget = set_test_local_budget(Some(7400 * MB), Some(Box::new(move || Some(usage_q.load(Ordering::Acquire)))));

        let epoch0 = local_budget_reclaim_open_epoch();
        let done0 = test_local_reclaim_finished_count();
        placements::note_use(raw_rt_a);
        let _ = title_textures::forget(raw_srv_b);
        wait_for_test_local_reclaim_finish(done0, Duration::from_secs(5));

        assert!(placements::is_remap_pending(raw_rt_a));
        assert!(title_textures::is_remap_pending_for_test(raw_srv_a));
        assert_eq!(local_budget_reclaim_open_epoch(), epoch0, "closed reclaim must not bump epoch");

        // While usage stays over budget, timer polls must keep both pending and epoch unchanged.
        let done_after_first = test_local_reclaim_finished_count();
        std::thread::sleep(Duration::from_millis(60));
        assert!(placements::is_remap_pending(raw_rt_a));
        assert!(title_textures::is_remap_pending_for_test(raw_srv_a));
        assert_eq!(local_budget_reclaim_open_epoch(), epoch0);
        assert_eq!(
            test_local_reclaim_finished_count(),
            done_after_first,
            "over-budget timer polls must not trigger reclaim_under_pressure"
        );

        // Even when usage drops into `(budget - pages_pool_heap, budget - 4 MB]` (where a 4 MB
        // sparse heap would fit, but a pages pool heap does NOT), the timer poll must NOT clear
        // the reclaim cooldown, must NOT trigger a reclaim, and must NOT churn RECLAIM_OPEN_EPOCH!
        let gap_usage = 7400 * MB - (pages_pool_heap_bytes() / 2);
        usage.store(gap_usage, Ordering::Release);
        std::thread::sleep(Duration::from_millis(70));
        assert!(placements::is_remap_pending(raw_rt_a));
        assert!(title_textures::is_remap_pending_for_test(raw_srv_a));
        assert_eq!(
            local_budget_reclaim_open_epoch(),
            epoch0,
            "timer poll must check pages pool heap size before bumping epoch for pending remaps"
        );
        assert_eq!(
            test_local_reclaim_finished_count(),
            done_after_first,
            "timer poll in (budget - pages_heap, budget] must never start reclaim_under_pressure"
        );

        // Now local usage drops below `budget - pages_pool_heap` with ZERO new refusals or calls into UCL!
        let retries0 = test_open_retries_finished();
        usage.store(7000 * MB, Ordering::Release);

        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if test_open_retries_finished() > retries0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        drop(_poll_guard);

        assert!(
            local_budget_reclaim_open_epoch() > epoch0,
            "worker timer poll must bump RECLAIM_OPEN_EPOCH once usage drops under budget"
        );
        assert_eq!(
            test_local_reclaim_finished_count(),
            done_after_first,
            "timer recovery must not trigger an extra reclaim pass"
        );
        assert!(!placements::is_remap_pending(raw_rt_a), "worker timer must remap pending placement target");
        assert!(!title_textures::is_remap_pending_for_test(raw_srv_a), "worker timer must remap pending title_texture");
        {
            let g = PAGES.lock().unwrap();
            let p = g[&dev_key].as_ref().unwrap();
            assert!(p.targets[&raw_rt_a].mapped, "rt_a must be mapped after timer recovery");
            assert!(p.targets[&raw_srv_a].mapped, "srv_a must be mapped after timer recovery");
        }

        placements::gone(raw_rt_a);
        placements::gone(raw_rt_b);
        let _ = title_textures::forget(raw_srv_a);
        if let Some(mut p) = PAGES.lock().unwrap().remove(&dev_key).flatten() {
            p.unmap(&rt_a, total);
            p.unmap(&srv_a, total);
            let _ = p.fence.SetEventOnCompletion(p.value, windows::Win32::Foundation::HANDLE::default());
            drop(p);
        }
        drop((rt_a, rt_b, srv_a, srv_b, backing));
    }
}

#[test]
fn parse_residency_headroom_and_resolve_config() {
    assert_eq!(parse_residency_headroom(None), HeadroomSetting::Default);
    assert_eq!(parse_residency_headroom(Some("")), HeadroomSetting::Default);
    assert_eq!(parse_residency_headroom(Some("  ")), HeadroomSetting::Default);
    assert_eq!(parse_residency_headroom(Some("0")), HeadroomSetting::Disabled);
    assert_eq!(parse_residency_headroom(Some(" 0 ")), HeadroomSetting::Disabled);
    assert_eq!(parse_residency_headroom(Some("00")), HeadroomSetting::Disabled);
    assert_eq!(parse_residency_headroom(Some("512")), HeadroomSetting::Explicit(512 * MB));
    assert_eq!(parse_residency_headroom(Some(" 1024 \t")), HeadroomSetting::Explicit(1024 * MB));
    assert_eq!(parse_residency_headroom(Some("-1")), HeadroomSetting::Invalid);
    assert_eq!(parse_residency_headroom(Some("512MB")), HeadroomSetting::Invalid);
    assert_eq!(parse_residency_headroom(Some(&u64::MAX.to_string())), HeadroomSetting::Invalid);

    // Unset local + unset headroom -> disabled (zero switch-off overhead).
    assert_eq!(resolve_config(None, None), BudgetConfig::disabled());
    assert!(!resolve_config(None, None).is_active());

    // UCL_LOCAL_BUDGET set + unset headroom -> enables default 512 MB total headroom too.
    assert_eq!(
        resolve_config(Some("7400"), None),
        BudgetConfig {
            local_bytes: Some(7400 * MB),
            local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB),
        }
    );

    // UCL_LOCAL_BUDGET set + headroom=0 -> explicitly disables total headroom while keeping local cap.
    assert_eq!(
        resolve_config(Some("7400"), Some("0")),
        BudgetConfig::local_only(7400 * MB)
    );

    // UCL_LOCAL_BUDGET set + invalid headroom -> falls back to default 512 MB headroom.
    assert_eq!(
        resolve_config(Some("7400"), Some("bogus")),
        BudgetConfig {
            local_bytes: Some(7400 * MB),
            local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB),
        }
    );

    // UCL_LOCAL_BUDGET unset + explicit headroom -> standalone total-residency ceiling active.
    assert_eq!(
        resolve_config(None, Some("768")),
        BudgetConfig { local_bytes: None, local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(768 * MB) }
    );
    assert!(resolve_config(None, Some("768")).is_active());
}

#[test]
fn total_residency_ceiling_pure_boundaries_and_realps3c_cliff() {
    let cfg = BudgetConfig {
        local_bytes: Some(7400 * MB),
        local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB),
    };
    let heap = 16 * MB;
    // Exact OS budgets on the 6 GiB laptop GPU: local 5226 MB + non-local 7395 MB = 12621 MB.
    // With 512 MB headroom, effective ceiling = 12109 MB.
    let make_sample = |local_mb: u64, nl_mb: u64| MemorySample {
        local_usage: local_mb * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: nl_mb * MB,
        non_local_os_budget: 7395 * MB,
    };

    // Peak of a healthy run (6982 + 4983 = 11965 MB) + 16 MB <= 12109 MB -> allowed.
    assert_eq!(check_ceilings(make_sample(6982, 4983), heap, cfg), None);

    // Exact fit at effective ceiling (12093 + 16 = 12109 MB) -> allowed.
    assert_eq!(check_ceilings(make_sample(6800, 5293), heap, cfg), None);

    // 1 byte past effective ceiling while local (6800 MB) is still well under UCL_LOCAL_BUDGET (7400 MB) -> refused!
    let one_over = MemorySample {
        local_usage: 6800 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 5293 * MB + 1,
        non_local_os_budget: 7395 * MB,
    };
    let reason = check_ceilings(one_over, heap, cfg).expect("1 byte over total ceiling must refuse");
    assert_eq!(
        reason,
        RefusalReason::TotalResidency {
            local_usage: 6800 * MB,
            non_local_usage: 5293 * MB + 1,
            total_usage: 12093 * MB + 1,
            total_os_budget: 12621 * MB,
            headroom: 512 * MB,
            effective_ceiling: 12109 * MB,
        }
    );
    let desc = reason.describe(heap);
    assert!(desc.contains("total residency ceiling"), "got: {desc}");
    assert!(desc.contains("12109 MB"), "got: {desc}");
    assert!(desc.contains("512 MB headroom"), "got: {desc}");

    // Exact wedge cliff (6865 + 5755 = 12620 MB, +32 MB target pool): local < 7400, total refused.
    assert!(matches!(
        check_ceilings(make_sample(6865, 5755), 32 * MB, cfg),
        Some(RefusalReason::TotalResidency { .. })
    ));

    // Local budget still fires independently when non-local is small (7410 + 2000 = 9410 <= 12109).
    let local_reason = check_ceilings(make_sample(7410, 2000), heap, cfg).expect("local over must refuse");
    assert!(matches!(local_reason, RefusalReason::Local { .. }));
    assert!(local_reason.describe(heap).contains("local budget:"));

    // Missing / failed NON_LOCAL query (`non_local_os_budget == 0`, e.g. vkd3d-proton/DXVK or a
    // failed QueryVideoMemoryInfo(NON_LOCAL)): skip the total check rather than comparing local
    // (~6.9 GB) against local.Budget - headroom (~4.7 GB) and refusing every pool heap.
    let missing_nl = MemorySample {
        local_usage: 6900 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 0,
        non_local_os_budget: 0,
    };
    assert_eq!(
        check_ceilings(missing_nl, heap, cfg),
        None,
        "missing non_local_os_budget must skip total check while local < UCL_LOCAL_BUDGET"
    );
    let standalone_cfg = BudgetConfig { local_bytes: None, local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB) };
    assert_eq!(
        check_ceilings(missing_nl, heap, standalone_cfg),
        None,
        "standalone total check must also skip when non_local_os_budget == 0"
    );
    // UCL_LOCAL_BUDGET still enforces the local ceiling independently when non_local_os_budget == 0.
    let missing_nl_local_over = MemorySample { local_usage: 7410 * MB, ..missing_nl };
    assert!(matches!(
        check_ceilings(missing_nl_local_over, heap, cfg),
        Some(RefusalReason::Local { .. })
    ));
    // Missing local_os_budget with non_local_os_budget > 0 also skips the total check.
    let missing_local_budget = MemorySample {
        local_usage: 4000 * MB,
        local_os_budget: 0,
        non_local_usage: 4000 * MB,
        non_local_os_budget: 7395 * MB,
    };
    assert_eq!(check_ceilings(missing_local_budget, heap, standalone_cfg), None);

    // status_line must also omit the total residency ceiling suffix when non_local_os_budget == 0.
    let mut tracker = LocalBudgetTracker::new();
    let line = tracker
        .status_line(
            cfg,
            Some(Segment { usage: 6900 * MB, budget: 5226 * MB }),
            Some(Segment { usage: 0, budget: 0 }),
        )
        .expect("status line active");
    assert!(
        !line.contains("total "),
        "status line must not print a bogus local-only total ceiling when non_local budget is 0: {line}"
    );

    // Unknown (0) OS budget or OS budget <= headroom fails open instead of bricking at 0 MB.
    let zero_os = MemorySample::local_only(6897 * MB);
    assert_eq!(check_ceilings(zero_os, heap, standalone_cfg), None);
    let tiny_os = MemorySample {
        local_usage: 100 * MB,
        local_os_budget: 200 * MB,
        non_local_usage: 50 * MB,
        non_local_os_budget: 200 * MB,
    };
    assert_eq!(check_ceilings(tiny_os, heap, standalone_cfg), None);

    // Saturation guard: u64::MAX usage must saturate, never wrap.
    let sat = MemorySample {
        local_usage: u64::MAX - 8,
        local_os_budget: 5226 * MB,
        non_local_usage: 100 * MB,
        non_local_os_budget: 7395 * MB,
    };
    assert!(matches!(check_ceilings(sat, heap, standalone_cfg), Some(RefusalReason::TotalResidency { .. })));
}

#[test]
fn total_residency_tracker_note_alloc_reclaim_and_status_line() {
    let mut tracker = LocalBudgetTracker::new();
    let t0 = Instant::now();
    let cfg = BudgetConfig {
        local_bytes: Some(7400 * MB),
        local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB),
    };
    let heap = 32 * MB;
    let sample = |local_mb: u64, nl_mb: u64| MemorySample {
        local_usage: local_mb * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: nl_mb * MB,
        non_local_os_budget: 7395 * MB,
    };

    // Start 49 MB below the 12109 MB total ceiling: first 32 MB alloc allowed.
    let queries = Cell::new(0u32);
    assert_eq!(
        tracker.check_residency(t0, heap, cfg, || {
            queries.set(queries.get() + 1);
            Some(sample(6360, 5700)) // total = 12060 MB
        }),
        CheckDecision::Allow
    );
    assert_eq!(queries.get(), 1);

    // Optimistic note_alloc(32 MB) pushes estimated total to 12092 MB; next 32 MB would reach
    // 12124 > 12109, so tracker MUST confirm with a fresh DXGI query inside the 100 ms TTL.
    tracker.note_alloc(heap);
    let d1 = tracker.check_residency(t0 + Duration::from_millis(10), heap, cfg, || {
        queries.set(queries.get() + 1);
        Some(sample(6400, 5700)) // real total = 12100 MB; + 32 > 12109
    });
    assert_eq!(queries.get(), 2, "burst note_alloc crossing total ceiling must confirm via DXGI");
    let (before, reason) = match d1 {
        CheckDecision::Refuse { before, reason: r @ RefusalReason::TotalResidency { .. }, request_reclaim: true, .. } => (before, r),
        other => panic!("expected TotalResidency refusal with reclaim, got {other:?}"),
    };
    assert_eq!(tracker.total_residency_refusals(), 1);

    // Reclaim drops non-local (or local) by 150 MB -> total 11950 + 32 <= 12109 -> clears cooldown.
    let freed = tracker.finish_reclaim_sample(
        t0 + Duration::from_millis(15),
        before,
        heap,
        cfg,
        reason,
        Some(sample(6350, 5600)),
    );
    assert_eq!(freed, 150 * MB);
    assert_eq!(tracker.totals(), (150 * MB, 1));

    // Periodic status line includes both local and total residency ceiling + total refusal count.
    let line = tracker
        .status_line(
            cfg,
            Some(Segment { usage: 6350 * MB, budget: 5226 * MB }),
            Some(Segment { usage: 5600 * MB, budget: 7395 * MB }),
        )
        .expect("status line");
    assert!(
        line.contains("total 11950 / 12109 MB (non-local 5600 MB, os 12621 - 512 MB, total refusals 1)"),
        "got: {line}"
    );

    // Standalone total-only config (`local_bytes: None`) formats `budget none` cleanly.
    let total_only = BudgetConfig { local_bytes: None, local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB) };
    let line2 = tracker
        .status_line(
            total_only,
            Some(Segment { usage: 6350 * MB, budget: 5226 * MB }),
            Some(Segment { usage: 5600 * MB, budget: 7395 * MB }),
        )
        .expect("standalone total status line");
    assert!(line2.contains("budget none,"), "got: {line2}");
    assert!(line2.contains("total 11950 / 12109 MB"), "got: {line2}");

    // Mixed cooldown transitions:
    // (a) TotalResidency reclaim ending still over total ceiling arms 1 s cooldown.
    let t_over = t0 + CACHE_TTL + Duration::from_millis(50);
    let d_over = tracker.check_residency(t_over, heap, cfg, || Some(sample(6850, 5400))); // total = 12250
    let (b_over, r_over) = match d_over {
        CheckDecision::Refuse { before, reason: r @ RefusalReason::TotalResidency { .. }, request_reclaim: true, .. } => (before, r),
        other => panic!("expected TotalResidency refusal with reclaim, got {other:?}"),
    };
    let _ = tracker.finish_reclaim_sample(t_over + Duration::from_millis(5), b_over, heap, cfg, r_over, Some(sample(6820, 5400)));
    assert!(matches!(
        tracker.check_residency(t_over + CACHE_TTL + Duration::from_millis(10), heap, cfg, || Some(sample(6820, 5400))),
        CheckDecision::Refuse { request_reclaim: false, .. }
    ), "TotalResidency reclaim ending still over ceiling must arm 1 s cooldown");

    // (b) Local refusal when BOTH ceilings are exceeded: reclaim drops local under 7400 while
    //     total stays over 12109 -> cooldown MUST stay armed.
    let t_both = t_over + RECLAIM_COOLDOWN + Duration::from_millis(20);
    let d_both = tracker.check_residency(t_both, heap, cfg, || Some(sample(7450, 4800))); // local>7400 & total=12250>12109
    let (b_both, r_both) = match d_both {
        CheckDecision::Refuse { before, reason: r @ RefusalReason::Local { .. }, request_reclaim: true, .. } => (before, r),
        other => panic!("expected Local refusal with reclaim, got {other:?}"),
    };
    let _ = tracker.finish_reclaim_sample(t_both + Duration::from_millis(5), b_both, heap, cfg, r_both, Some(sample(7350, 4800))); // local<7400, total=12150>12109
    assert!(matches!(
        tracker.check_residency(t_both + CACHE_TTL + Duration::from_millis(10), heap, cfg, || Some(sample(7350, 4800))),
        CheckDecision::Refuse { reason: RefusalReason::TotalResidency { .. }, request_reclaim: false, .. }
    ), "dropping local below local_budget while total stays over ceiling must keep cooldown armed");

    // Once sample drops below BOTH ceilings, cooldown clears immediately.
    let t_clear = t_both + CACHE_TTL + Duration::from_millis(200);
    assert_eq!(tracker.check_residency(t_clear, heap, cfg, || Some(sample(6500, 5000))), CheckDecision::Allow);
    assert!(matches!(
        tracker.check_residency(t_clear + CACHE_TTL + Duration::from_millis(10), heap, cfg, || Some(sample(6850, 5400))),
        CheckDecision::Refuse { reason: RefusalReason::TotalResidency { .. }, request_reclaim: true, .. }
    ), "falling under both ceilings must clear cooldown");

    // `should_open_budget_retries` strict boundary & local-to-non-local spill tests:
    let tr_reason = RefusalReason::TotalResidency {
        local_usage: 6900 * MB,
        non_local_usage: 5200 * MB,
        total_usage: 12100 * MB,
        total_os_budget: 12621 * MB,
        headroom: 512 * MB,
        effective_ceiling: 12109 * MB,
    };
    // Exact ceiling (12109 MB, 0 bytes free) must NOT wake retries even if freed > 0.
    assert!(
        !should_open_budget_retries(sample(6920, 5200), sample(6909, 5200), 64 * MB, cfg, tr_reason),
        "landing exactly on ceiling (0 bytes free) must not wake retries"
    );
    // Local-to-non-local spill (local dropped 10 MB, non-local grew 15 MB -> total grew 5 MB, freed == 0)
    // must NOT wake retries even though total (12105) < ceiling (12109).
    assert!(
        !should_open_budget_retries(sample(6900, 5200), sample(6890, 5215), 64 * MB, cfg, tr_reason),
        "local-to-non-local spill with zero net total freed must not wake retries"
    );
    // Genuine 10 MB total drop below ceiling (12090 < 12109, freed = 10 MB) opens retries for smaller pools.
    assert!(
        should_open_budget_retries(sample(6900, 5200), sample(6890, 5200), 64 * MB, cfg, tr_reason),
        "strictly positive freed bytes strictly below ceiling must open retries for smaller pools"
    );
}

/// Deterministic `WorkerWake::Poll` recovery test on a `NON_LOCAL` drop while `LOCAL` stays
/// constant and well below `UCL_LOCAL_BUDGET`:
/// 1. Refusal leaves a placement target pending remap (`local = 6800 < 7400`, `non_local = 5400`,
///    `total = 12200 > 12109`).
/// 2. Dropping `non_local` into `(ceiling - pages_pool_heap, ceiling]` (`5280 MB`, `total = 12080`,
///    `12080 + 64 > 12109`) must NOT bump `RECLAIM_OPEN_EPOCH` or run an extra reclaim pass.
/// 3. Dropping `non_local` below `ceiling - pages_pool_heap` (`5100 MB`, `total = 11900`) wakes
///    `WorkerWake::Poll`, bumps `RECLAIM_OPEN_EPOCH`, and remaps the pending target with ZERO new
///    refusals or reclaim runs.
#[test]
fn pending_remaps_recover_via_worker_timer_on_non_local_drop() {
    use crate::hle::d3d12x::placements::{self, Backing, Kind};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let dev_key = dev.as_raw() as usize;

    unsafe {
        let Some(pages) = Pages::new(&dev) else {
            return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let make_res = || -> ID3D12Resource {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).expect("CreateReservedResource");
            r.unwrap()
        };
        let rt_a = make_res();
        let rt_b = make_res();
        let mut total = 0u32;
        dev.GetResourceTiling(&rt_a, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
        assert!(total >= 2);
        let raw_rt_a = rt_a.as_raw() as usize;
        let raw_rt_b = rt_b.as_raw() as usize;
        let va = 0x39_0000_0000usize;
        let span = total as usize * PAGE;

        let prev_pages = {
            let mut g = PAGES.lock().unwrap();
            let mut p = pages;
            p.targets.insert(
                raw_rt_a,
                Target {
                    va,
                    console_bytes: Some(span as u64),
                    total,
                    mapped: false,
                    used: Vec::new(),
                    used_extra: Vec::new(),
                    levels: None,
                    texels: None,
                    recycle: None,
                    touch_mask: 0,
                    upload_skipped_while_unmapped: false,
                },
            );
            g.insert(dev_key, Some(p))
        };

        struct Cleanup {
            dev_key: usize,
            raw_rt_a: usize,
            raw_rt_b: usize,
            rt_a: ID3D12Resource,
            _rt_b: ID3D12Resource,
            total: u32,
            prev_pages: Option<Option<Pages>>,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                placements::gone(self.raw_rt_a);
                placements::gone(self.raw_rt_b);
                if let Some(mut p) = PAGES.lock().unwrap().remove(&self.dev_key).flatten() {
                    unsafe {
                        p.unmap(&self.rt_a, self.total);
                        let _ = p.fence.SetEventOnCompletion(p.value, windows::Win32::Foundation::HANDLE::default());
                    }
                    drop(p);
                }
                if let Some(prev) = self.prev_pages.take() {
                    PAGES.lock().unwrap().insert(self.dev_key, prev);
                }
                reset_global_local_budget_for_test();
            }
        }
        let _cleanup = Cleanup { dev_key, raw_rt_a, raw_rt_b, rt_a, _rt_b: rt_b, total, prev_pages };

        let _ = placements::placed(raw_rt_a, va, (va, va + span), Backing::Pages(dev_key), Kind::Target, &desc);
        let _ = placements::placed(raw_rt_b, va + PAGE, (va + PAGE, va + 2 * PAGE), Backing::Pages(dev_key), Kind::Target, &desc);
        assert!(placements::is_superseded(raw_rt_a));

        // Local stays constant at 6800 MB (< 7400 MB local budget); non-local drives total across 12109 MB.
        let nl_mb = Arc::new(AtomicU64::new(5400));
        let make_sample = |nl: u64| LocalBudgetMemorySample {
            local_usage: 6800 * MB,
            local_os_budget: 5226 * MB,
            non_local_usage: nl * MB,
            non_local_os_budget: 7395 * MB,
        };
        let cfg = LocalBudgetConfig {
            local_bytes: Some(7400 * MB),
            local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB),
        };
        let nl_q = Arc::clone(&nl_mb);
        let _budget = set_test_residency_budget(
            cfg,
            Some(Box::new(move || Some(make_sample(nl_q.load(Ordering::Acquire))))),
        );
        let nl_h = Arc::clone(&nl_mb);
        let _reclaim_hook = set_test_residency_reclaim_hook(move |_, _, _| {
            Some(make_sample(nl_h.load(Ordering::Acquire)))
        });
        let nl_p = Arc::clone(&nl_mb);
        let _poll_guard = set_test_residency_poll_usage(20, move || Some(make_sample(nl_p.load(Ordering::Acquire))));

        let done0 = test_local_reclaim_finished_count();
        placements::note_use(raw_rt_a);
        assert!(placements::is_remap_pending(raw_rt_a), "total-residency refusal must queue pending remap");
        wait_for_test_local_reclaim_finish(done0, Duration::from_secs(5));
        let done_after_first = test_local_reclaim_finished_count();

        // Drop non-local into (ceiling - pages_pool_heap, ceiling]: total + pages_pool_heap > 12109 MB
        // -> poll MUST NOT bump RECLAIM_OPEN_EPOCH or start reclaim.
        let pool_mb = (pages_pool_heap_bytes() >> 20).max(2);
        let hold_nl_mb = 12_109 - 6800 - (pool_mb / 2);
        let epoch0 = local_budget_reclaim_open_epoch();
        nl_mb.store(hold_nl_mb, Ordering::Release);
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(
            local_budget_reclaim_open_epoch(),
            epoch0,
            "total in (ceiling - pages_heap, ceiling] must not bump RECLAIM_OPEN_EPOCH"
        );
        assert_eq!(
            test_local_reclaim_finished_count(),
            done_after_first,
            "timer poll must not trigger reclaim_under_pressure"
        );
        assert!(placements::is_remap_pending(raw_rt_a));

        // Now non-local drops to 5100 MB (total 11900 + 64 <= 12109) with ZERO new refusals.
        let retries0 = test_open_retries_finished();
        nl_mb.store(5100, Ordering::Release);
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && test_open_retries_finished() <= retries0 {
            std::thread::sleep(Duration::from_millis(10));
        }

        assert!(
            local_budget_reclaim_open_epoch() > epoch0,
            "worker timer poll must bump RECLAIM_OPEN_EPOCH once non-local drops total under ceiling"
        );
        assert_eq!(test_local_reclaim_finished_count(), done_after_first);
        assert!(!placements::is_remap_pending(raw_rt_a), "worker timer must remap pending target on non-local drop");
        assert!(PAGES.lock().unwrap()[&dev_key].as_ref().unwrap().targets[&raw_rt_a].mapped);
    }
}

/// Real call-site regression test reproducing the exact `realps3c-a` gap:
/// `UCL_LOCAL_BUDGET=7400` is active and `local=6897 MB < 7400 MB`, while `non_local=5755 MB`
/// pushes `local + non_local = 12652 MB` past `OS local.Budget (5226) + non_local.Budget (7395)
/// - 512 MB headroom = 12109 MB`. `alloc_pool_heap` under `PAGES.lock()` MUST refuse immediately,
/// wake `ucl-local-reclaim` off-thread, and succeed once reclaim drops total residency under ceiling.
#[test]
fn alloc_pool_heap_refuses_on_total_residency_even_when_local_under_local_budget() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    let caller_tid = std::thread::current().id();
    let done_before = test_local_reclaim_finished_count();
    let local_mb = Arc::new(AtomicU64::new(6897));
    let nl_mb = Arc::new(AtomicU64::new(5755));
    let local_hook = Arc::clone(&local_mb);
    let nl_hook = Arc::clone(&nl_mb);
    let (tx, rx) = mpsc::channel();

    let _hook = set_test_residency_reclaim_hook(move |worker_tid, before, alloc| {
        // Reclaim frees 600 MB of local pool heaps -> total drops 12652 -> 12052 MB (<= 12109 - 16).
        local_hook.store(6297, Ordering::Release);
        let nl = nl_hook.load(Ordering::Acquire);
        let _ = tx.send((worker_tid, before, alloc));
        Some(LocalBudgetMemorySample {
            local_usage: 6297 * MB,
            local_os_budget: 5226 * MB,
            non_local_usage: nl * MB,
            non_local_os_budget: 7395 * MB,
        })
    });

    let cfg = LocalBudgetConfig {
        local_bytes: Some(7400 * MB),
        local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB),
    };
    let lq = Arc::clone(&local_mb);
    let nq = Arc::clone(&nl_mb);
    let _budget = set_test_residency_budget(
        cfg,
        Some(Box::new(move || {
            Some(LocalBudgetMemorySample {
                local_usage: lq.load(Ordering::Acquire) * MB,
                local_os_budget: 5226 * MB,
                non_local_usage: nq.load(Ordering::Acquire) * MB,
                non_local_os_budget: 7395 * MB,
            })
        })),
    );

    {
        let _pages_guard = PAGES.lock().unwrap();
        let alloc = unsafe { alloc_pool_heap(&dev, 256) };
        assert!(
            matches!(alloc, PoolHeapAlloc::RefusedBudget),
            "total residency over OS budgets - headroom must refuse even when local (6897 MB) < UCL_LOCAL_BUDGET (7400 MB)"
        );
    }

    let (worker_tid, before, alloc) = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("ucl-local-reclaim must wake on total-residency refusal");
    assert_ne!(worker_tid, caller_tid, "reclaim must never run inline under PAGES.lock()");
    assert_eq!(before.local_usage, 6897 * MB);
    assert_eq!(before.non_local_usage, 5755 * MB);
    assert_eq!(alloc, 16 * MB);

    wait_for_test_local_reclaim_finish(done_before, Duration::from_secs(5));
    let line = local_budget_status_line(
        Some(Segment { usage: 6297 * MB, budget: 5226 * MB }),
        Some(Segment { usage: 5755 * MB, budget: 7395 * MB }),
    )
    .expect("status line");
    assert!(line.contains("reclaimed 600 MB"), "got: {line}");
    assert!(line.contains("total refusals 1"), "got: {line}");

    let got = unsafe { alloc_pool_heap(&dev, 1) };
    assert!(
        matches!(got, PoolHeapAlloc::Heap(_)),
        "after total residency drops below effective ceiling, alloc_pool_heap must succeed"
    );
}

/// Opt-in live-GPU 2-queue residency-cliff test (kept `#[ignore]` out of the default parallel
/// suite because it allocates gigabytes of video memory for a few seconds).
///
/// Mirrors the `realps3c-a` wedge setup:
/// 1. Arms an unsatisfied cross-queue `q_compute.Wait(fence, 10) + ExecuteCommandLists` (like `q3`/`q4`).
/// 2. Allocates `DEFAULT` heaps up to the OS local budget (`lb`) and then `UPLOAD` heaps until
///    `local + non_local` crosses `OS local.Budget + OS non_local.Budget - headroom`.
/// 3. Verifies `local_budget::check(&dev, 64 MB)` refuses with `TotalResidency` BEFORE reaching
///    the `dxgmms2` `MakeResident` cliff, so recording on `cl_direct` stays unblocked while
///    `q_compute` is still waiting on `fence` (guarded by an 8 s escape watchdog so a regression
///    fails cleanly instead of leaving the host pinned at the cliff).
/// 4. Always signals the fence, drains the worker, resets `TRACKER`/`st.poll`, and frees every
///    heap on drop in strict RAII order while `_global` and `_no_reclaim` are still held.
#[test]
#[ignore = "allocates up to the adapter residency cliff; run explicitly with -- --ignored --nocapture"]
fn gpu_two_queue_residency_cliff_ceiling_prevents_wedge() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use windows::Win32::Graphics::Dxgi::*;

    const HEADROOM_MB: u64 = 512;
    const MAX_TEST_BUDGET_MB: u64 = 20 * 1024;
    const CHUNK_BYTES: u64 = 64 * MB;

    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
            return crate::gpu::recomp::runner::skip_test("no DXGI factory");
        };
        let mut chosen: Option<(u64, IDXGIAdapter3)> = None;
        for idx in 0..8u32 {
            let Ok(a1) = factory.EnumAdapters1(idx) else { break };
            let Ok(desc) = a1.GetDesc1() else { continue };
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 || desc.DedicatedVideoMemory == 0 {
                continue;
            }
            if let Ok(a3) = a1.cast::<IDXGIAdapter3>() {
                let vram = desc.DedicatedVideoMemory as u64;
                if chosen.as_ref().is_none_or(|(best, _)| vram > *best) {
                    chosen = Some((vram, a3));
                }
            }
        }
        let Some((_, adapter)) = chosen else {
            return crate::gpu::recomp::runner::skip_test("no discrete hardware adapter");
        };

        let query_segments = || -> Option<(u64, u64, u64, u64)> {
            let mut l = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            let mut nl = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut l).ok()?;
            let (nl_u, nl_b) = adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut nl)
                .ok()
                .map_or((0, 0), |_| (nl.CurrentUsage, nl.Budget));
            Some((l.CurrentUsage, l.Budget, nl_u, nl_b))
        };

        let Some((_, lb, _, nlb)) = query_segments() else {
            return crate::gpu::recomp::runner::skip_test("QueryVideoMemoryInfo unsupported");
        };
        let total_os_budget = lb.saturating_add(nlb);
        if total_os_budget <= HEADROOM_MB * MB || (total_os_budget >> 20) > MAX_TEST_BUDGET_MB {
            return crate::gpu::recomp::runner::skip_test(
                "adapter total OS budget outside bounded cliff test range",
            );
        }

        let adapter_unk: windows::core::IUnknown = adapter.cast().unwrap();
        let Ok(dev) = crate::gpu::agility::create_device(
            Some(&adapter_unk),
            windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
        ) else {
            return crate::gpu::recomp::runner::skip_test("D3D12CreateDevice failed on hardware adapter");
        };

        let make_queue = |ty| -> ID3D12CommandQueue {
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() })
                .expect("CreateCommandQueue")
        };
        let q_compute = make_queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let done_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("done_fence");

        let make_buf = |ty: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: 65536,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                state,
                None,
                &mut r,
            )
            .expect("buffer");
            r.unwrap()
        };
        let sdef = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        let sup = make_buf(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);

        let ca_c: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let cl_c: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &ca_c, None).unwrap();
        cl_c.CopyBufferRegion(&sdef, 0, &sup, 0, 4096);
        cl_c.Close().unwrap();

        let ca_d: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let cl_d: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &ca_d, None).unwrap();

        // Declare global lock and hooks BEFORE `guard` so `guard` always drops FIRST (even on
        // panic or early `skip_test`), draining `ucl-local-reclaim` while `_no_reclaim` is still alive.
        let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _global = test_local_budget_global_lock();
        reset_global_local_budget_for_test();
        let cfg = LocalBudgetConfig {
            local_bytes: None,
            local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(HEADROOM_MB * MB),
        };
        let _budget = set_test_residency_budget(cfg, None);
        let _no_reclaim = set_test_residency_reclaim_hook(|_, before, _| Some(before));

        struct CliffGuard {
            heaps: Vec<ID3D12Heap>,
            fence: ID3D12Fence,
            done_fence: ID3D12Fence,
            wait_armed: bool,
            signal_armed: bool,
            wait_reclaim_past: Option<u64>,
        }
        impl Drop for CliffGuard {
            fn drop(&mut self) {
                if self.wait_armed {
                    let _ = unsafe { self.fence.Signal(10) };
                }
                if self.signal_armed {
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while unsafe { self.done_fence.GetCompletedValue() } < 1 && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                self.heaps.clear();
                if let Some(prev) = self.wait_reclaim_past {
                    wait_for_test_local_reclaim_finish(prev, Duration::from_secs(5));
                }
                reset_global_local_budget_for_test();
            }
        }
        let mut guard = CliffGuard {
            heaps: Vec::new(),
            fence: fence.clone(),
            done_fence: done_fence.clone(),
            wait_armed: false,
            signal_armed: false,
            wait_reclaim_past: None,
        };

        // Arm unsatisfied cross-queue Wait(fence, 10) on q_compute before approaching the ceiling.
        q_compute.Wait(&fence, 10).expect("q_compute.Wait");
        guard.wait_armed = true;
        q_compute.ExecuteCommandLists(&[Some(cl_c.cast::<ID3D12CommandList>().unwrap())]);
        q_compute.Signal(&done_fence, 1).expect("q_compute.Signal");
        guard.signal_armed = true;

        // Fill DEFAULT up to `lb` (when a NON_LOCAL segment exists) and then UPLOAD until the
        // combined residency ceiling refuses, exercising the 2-segment split without driving
        // DEFAULT alone into local-segment VidMm compaction failure.
        let fill_start = Instant::now();
        let mut refused_by_ceiling = false;
        for heap_ty in [D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD] {
            while fill_start.elapsed() < Duration::from_secs(15) {
                if heap_ty == D3D12_HEAP_TYPE_DEFAULT && nlb > 0 {
                    if let Some((lu, _, _, _)) = query_segments() {
                        if lu >= lb {
                            break;
                        }
                    }
                }
                reset_global_local_budget_for_test();
                let done_before = test_local_reclaim_finished_count();
                if let CheckDecision::Refuse { reason: RefusalReason::TotalResidency { .. }, request_reclaim, .. } =
                    crate::hle::d3d12x::vram::local_budget::check(&dev, CHUNK_BYTES)
                {
                    if request_reclaim {
                        guard.wait_reclaim_past = Some(done_before);
                    }
                    refused_by_ceiling = true;
                    break;
                }
                let mut h: Option<ID3D12Heap> = None;
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: CHUNK_BYTES,
                    Properties: D3D12_HEAP_PROPERTIES { Type: heap_ty, ..Default::default() },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_NONE,
                };
                if dev.CreateHeap(&desc, &mut h).is_err() {
                    break;
                }
                if let Some(h) = h {
                    guard.heaps.push(h);
                }
            }
            if refused_by_ceiling {
                break;
            }
        }

        if !refused_by_ceiling {
            return crate::gpu::recomp::runner::skip_test(
                "adapter could not reach OS residency ceiling within bounded time/heaps",
            );
        }

        // Background escape watchdog: if a regression wedges `cl_d.CopyBufferRegion` inside
        // `NtGdiDdDDIDestroyAllocation2` waiting on `q_compute`, signal `fence=10` after 8 s so
        // recording unblocks, the assertion fails cleanly, and `CliffGuard::drop` frees all heaps.
        struct SendFence(ID3D12Fence);
        unsafe impl Send for SendFence {}
        let rec_done = Arc::new((Mutex::new(false), Condvar::new()));
        let watchdog_fired = Arc::new(AtomicBool::new(false));
        struct WatchdogGuard {
            done: Arc<(Mutex<bool>, Condvar)>,
            handle: Option<std::thread::JoinHandle<()>>,
        }
        impl Drop for WatchdogGuard {
            fn drop(&mut self) {
                {
                    let mut d = self.done.0.lock().unwrap_or_else(|e| e.into_inner());
                    *d = true;
                    self.done.1.notify_all();
                }
                if let Some(h) = self.handle.take() {
                    let _ = h.join();
                }
            }
        }
        let wd_done = Arc::clone(&rec_done);
        let wd_fired = Arc::clone(&watchdog_fired);
        let wd_fence = SendFence(fence.clone());
        let wd_handle = std::thread::spawn(move || {
            let (lock, cv) = &*wd_done;
            let mut d = lock.lock().unwrap_or_else(|e| e.into_inner());
            let deadline = Instant::now() + Duration::from_secs(8);
            while !*d {
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    wd_fired.store(true, Ordering::Release);
                    let _ = wd_fence.0.Signal(10);
                    return;
                };
                let (g, _) = cv.wait_timeout(d, rem).unwrap_or_else(|e| e.into_inner());
                d = g;
            }
        });
        let wd_guard = WatchdogGuard { done: Arc::clone(&rec_done), handle: Some(wd_handle) };

        // Because the ceiling stopped heap growth with HEADROOM_MB still free below OS budgets,
        // recording commands on cl_direct (forcing fresh 1 MiB driver pushbuffer slabs) MUST
        // complete promptly even while q_compute is still blocked on Wait(fence, 10).
        let rec_t0 = Instant::now();
        for _ in 0..40_000 {
            cl_d.CopyBufferRegion(&sdef, 0, &sup, 0, 64);
        }
        cl_d.Close().expect("cl_d.Close");
        let rec_ms = rec_t0.elapsed().as_millis();
        drop(wd_guard);

        assert!(
            !watchdog_fired.load(Ordering::Acquire),
            "recording wedged for >8 s and required escape watchdog Signal(10)!"
        );
        assert_eq!(done_fence.GetCompletedValue(), 0, "q_compute must still be waiting on fence");
        assert!(
            rec_ms < 4_000,
            "direct command-list recording wedged ({rec_ms} ms) despite total residency ceiling headroom"
        );
        drop(guard);
    }
}

#[test]
fn tracker_in_flight_reservation_blocks_local_and_total_overshoot_and_commits_without_double_counting() {
    let mut tracker = LocalBudgetTracker::new();
    let t0 = Instant::now();
    let local_cfg = BudgetConfig::local_only(7400 * MB);
    let queries = Cell::new(0u32);

    // 1. First 16 MB reservation fits (7370 + 16 = 7386 <= 7400) and moves 16 MB into in_flight_bytes.
    let d0 = tracker.try_reserve_residency(t0, 16 * MB, local_cfg, || {
        queries.set(queries.get() + 1);
        Some(MemorySample::local_only(7370 * MB))
    });
    assert_eq!(d0, CheckDecision::Allow);
    assert_eq!(tracker.in_flight_bytes(), 16 * MB);
    assert_eq!(queries.get(), 1);

    // 2. While 1st reservation is in flight, a 2nd 16 MB reservation would reach 7402 > 7400 and is refused.
    let d1 = tracker.try_reserve_residency(t0 + Duration::from_millis(1), 16 * MB, local_cfg, || {
        unreachable!("cached sample plus in_flight_bytes must refuse without extra DXGI query")
    });
    assert!(
        matches!(
            d1,
            CheckDecision::Refuse {
                reason: RefusalReason::Local { local_usage, local_budget },
                ..
            } if local_usage == 7386 * MB && local_budget == 7400 * MB
        ),
        "expected local refusal at projected 7386 MB, got {d1:?}"
    );
    assert_eq!(tracker.in_flight_bytes(), 16 * MB);

    // 3. A smaller 8 MB reservation still fits concurrently (7370 + 16 + 8 = 7394 <= 7400).
    let d2 = tracker.try_reserve_residency(t0 + Duration::from_millis(2), 8 * MB, local_cfg, || {
        unreachable!("cached sample fits")
    });
    assert_eq!(d2, CheckDecision::Allow);
    assert_eq!(tracker.in_flight_bytes(), 24 * MB);

    // 4. Rolling back the 1st 16 MB reservation unblocks a new 16 MB reservation.
    tracker.cancel_reservation(16 * MB);
    assert_eq!(tracker.in_flight_bytes(), 8 * MB);
    let d3 = tracker.try_reserve_residency(t0 + Duration::from_millis(3), 16 * MB, local_cfg, || {
        unreachable!("cached sample fits after rollback")
    });
    assert_eq!(d3, CheckDecision::Allow);
    assert_eq!(tracker.in_flight_bytes(), 24 * MB);

    // 5. Committing both reservations moves 24 MB from in_flight_bytes into cached usage (7370 -> 7394)
    //    with zero double-counting: an exact-fit 6 MB reservation still succeeds from cache.
    tracker.commit_reservation(8 * MB, 8 * MB);
    tracker.commit_reservation(16 * MB, 16 * MB);
    assert_eq!(tracker.in_flight_bytes(), 0);
    let d4 = tracker.try_reserve_residency(t0 + Duration::from_millis(4), 6 * MB, local_cfg, || {
        unreachable!("7394 + 6 == 7400 must fit without double-counting or extra DXGI query")
    });
    assert_eq!(d4, CheckDecision::Allow);
    assert_eq!(tracker.in_flight_bytes(), 6 * MB);
    tracker.cancel_reservation(6 * MB);
    assert_eq!(tracker.in_flight_bytes(), 0);

    // 6. Total-residency ceiling: local is well below local_bytes, but local + non_local + in_flight
    //    crosses (5226 + 7395 - 512) = 12109 MB.
    let mut total_tracker = LocalBudgetTracker::new();
    let total_cfg = BudgetConfig {
        local_bytes: Some(7400 * MB),
        local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB),
    };
    let sample = MemorySample {
        local_usage: 6800 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 5280 * MB,
        non_local_os_budget: 7395 * MB,
    };
    assert_eq!(
        total_tracker.try_reserve_residency(t0, 16 * MB, total_cfg, || Some(sample)),
        CheckDecision::Allow
    );
    assert_eq!(total_tracker.in_flight_bytes(), 16 * MB);

    let refused = total_tracker.try_reserve_residency(t0 + Duration::from_millis(1), 16 * MB, total_cfg, || {
        unreachable!("cached total sample plus in_flight_bytes must refuse")
    });
    assert!(
        matches!(
            refused,
            CheckDecision::Refuse {
                reason: RefusalReason::TotalResidency {
                    local_usage,
                    non_local_usage,
                    total_usage,
                    effective_ceiling,
                    ..
                },
                ..
            } if local_usage == 6816 * MB
                && non_local_usage == 5280 * MB
                && total_usage == 12096 * MB
                && effective_ceiling == 12109 * MB
        ),
        "expected TotalResidency refusal at projected 12096 MB, got {refused:?}"
    );
    total_tracker.cancel_reservation(16 * MB);
    assert_eq!(total_tracker.in_flight_bytes(), 0);
    assert_eq!(
        total_tracker.try_reserve_residency(t0 + Duration::from_millis(2), 16 * MB, total_cfg, || {
            unreachable!("cached sample fits again after rollback")
        }),
        CheckDecision::Allow
    );
}

#[test]
fn budget_reservation_raii_blocks_concurrent_thread_rolls_back_on_drop_and_commits_cleanly() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    struct SendDev(ID3D12Device);
    unsafe impl Send for SendDev {}

    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    let usage = Arc::new(AtomicU64::new(7370 * MB));
    let _hook = set_test_residency_reclaim_hook(|_, before, _| Some(before));
    let uq_main = Arc::clone(&usage);
    let _budget = set_test_local_budget(
        Some(7400 * MB),
        Some(Box::new(move || Some(uq_main.load(Ordering::Acquire)))),
    );

    // 1. Main thread pre-reserves 16 MB (7370 + 16 = 7386 <= 7400) while keeping CreateHeap unlocked.
    let done_before = test_local_reclaim_finished_count();
    let r1 = unsafe { reserve_local_budget(&dev, 16 * MB) }.expect("first 16 MB reservation must succeed");
    assert_eq!(local_budget_in_flight_bytes_for_test(), 16 * MB);

    // 2. Concurrent thread attempts a 2nd 16 MB reservation (projected 7386 + 16 = 7402 > 7400) -> refused.
    let (blocked_tx, blocked_rx) = mpsc::channel();
    let (drop_tx, drop_rx) = mpsc::channel();
    let dev2 = SendDev(dev.clone());
    let uq2 = Arc::clone(&usage);
    let handle = std::thread::spawn(move || {
        let _b2 = set_test_local_budget(
            Some(7400 * MB),
            Some(Box::new(move || Some(uq2.load(Ordering::Acquire)))),
        );
        let err = unsafe { reserve_local_budget(&dev2.0, 16 * MB) }
            .err()
            .expect("2nd concurrent 16 MB reservation must be blocked while 1st is in flight");
        assert!(
            matches!(
                err.reason,
                RefusalReason::Local { local_usage, local_budget }
                    if local_usage == 7386 * MB && local_budget == 7400 * MB
            ),
            "unexpected refusal reason: {:?}",
            err.reason
        );
        blocked_tx.send(()).unwrap();
        drop_rx.recv_timeout(Duration::from_secs(5)).expect("main thread must signal after drop");

        // 4. After main thread drops r1 (rolling back in_flight_bytes), 2nd reservation succeeds and commits.
        let r2 = unsafe { reserve_local_budget(&dev2.0, 16 * MB) }
            .expect("rollback of 1st reservation must unblock 2nd reservation");
        assert_eq!(local_budget_in_flight_bytes_for_test(), 16 * MB);
        r2.commit(16 * MB);
        assert_eq!(local_budget_in_flight_bytes_for_test(), 0);
    });

    blocked_rx.recv_timeout(Duration::from_secs(5)).expect("worker thread must observe refusal");
    // Wait for the async reclaim pass triggered by the refusal to settle before dropping r1.
    wait_for_test_local_reclaim_finish(done_before, Duration::from_secs(5));

    // 3. Drop r1 without committing (simulating CreateHeap failure / unwind) -> automatic rollback.
    drop(r1);
    assert_eq!(local_budget_in_flight_bytes_for_test(), 0);
    drop_tx.send(()).unwrap();
    handle.join().unwrap();

    // 5. r2 committed 16 MB on top of cached 7370 MB -> projected 7386 MB, in_flight == 0.
    //    An exact-fit 14 MB reservation must succeed (proving commit did not double-count!).
    let r3 = unsafe { reserve_local_budget(&dev, 14 * MB) }
        .expect("committed 16 MB + 14 MB == 7400 MB must fit without double-counting");
    assert_eq!(local_budget_in_flight_bytes_for_test(), 14 * MB);
    drop(r3);
    assert_eq!(local_budget_in_flight_bytes_for_test(), 0);
    reset_global_local_budget_for_test();
}

#[test]
fn budget_reservation_raii_blocks_total_residency_overshoot_and_recovers_on_drop() {
    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    let cfg = LocalBudgetConfig {
        local_bytes: Some(7400 * MB),
        local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB),
    };
    let sample = LocalBudgetMemorySample {
        local_usage: 6800 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 5280 * MB,
        non_local_os_budget: 7395 * MB,
    };
    let _hook = set_test_residency_reclaim_hook(|_, before, _| Some(before));
    let _budget = set_test_residency_budget(cfg, Some(Box::new(move || Some(sample))));

    // Total usage 12080 MB vs effective ceiling 12109 MB (29 MB free).
    let done_before = test_local_reclaim_finished_count();
    let r1 = unsafe { reserve_local_budget(&dev, 16 * MB) }.expect("first 16 MB fits total ceiling");
    assert_eq!(local_budget_in_flight_bytes_for_test(), 16 * MB);

    let err = unsafe { reserve_local_budget(&dev, 16 * MB) }
        .err()
        .expect("second 16 MB must refuse on TotalResidency while first is in flight");
    assert!(
        matches!(
            err.reason,
            RefusalReason::TotalResidency { total_usage, effective_ceiling, .. }
                if total_usage == 12096 * MB && effective_ceiling == 12109 * MB
        ),
        "unexpected refusal reason: {:?}",
        err.reason
    );
    wait_for_test_local_reclaim_finish(done_before, Duration::from_secs(5));

    // Dropping r1 restores in_flight_bytes to 0 and unblocks the 16 MB reservation.
    drop(r1);
    assert_eq!(local_budget_in_flight_bytes_for_test(), 0);

    let r2 = unsafe { reserve_local_budget(&dev, 16 * MB) }.expect("rollback must unblock total ceiling");
    r2.commit(16 * MB);
    assert_eq!(local_budget_in_flight_bytes_for_test(), 0);

    // 12080 + 16 (committed) + 13 == 12109 MB exact fit proves no double-counting.
    let r3 = unsafe { reserve_local_budget(&dev, 13 * MB) }
        .expect("exact-fit 13 MB after commit must succeed without double-counting");
    drop(r3);
    assert_eq!(local_budget_in_flight_bytes_for_test(), 0);
    reset_global_local_budget_for_test();
}

#[test]
fn prereserve_kill_switch_parses_env_and_bypasses_in_flight_accounting() {
    assert!(parse_prereserve_enabled(None), "default must enable pre-reservation");
    assert!(parse_prereserve_enabled(Some("")));
    assert!(parse_prereserve_enabled(Some("   ")));
    assert!(parse_prereserve_enabled(Some("1")));
    assert!(parse_prereserve_enabled(Some("true")));
    assert!(parse_prereserve_enabled(Some("ON")));
    assert!(!parse_prereserve_enabled(Some("0")));
    assert!(!parse_prereserve_enabled(Some(" false ")));
    assert!(!parse_prereserve_enabled(Some("OFF")));

    let mut tracker = LocalBudgetTracker::new();
    let t0 = Instant::now();
    let local_cfg = BudgetConfig::local_only(7400 * MB);
    let queries = Cell::new(0u32);

    // With prereserve=false (UCL_LOCAL_BUDGET_PRERESERVE=0), two overlapping 16 MB checks at
    // 7370 MB both allow without mutating in_flight_bytes (legacy check + post-alloc note_alloc).
    let d0 = tracker.try_reserve_residency_with(t0, 16 * MB, local_cfg, false, || {
        queries.set(queries.get() + 1);
        Some(MemorySample::local_only(7370 * MB))
    });
    assert_eq!(d0, CheckDecision::Allow);
    assert_eq!(tracker.in_flight_bytes(), 0);
    assert_eq!(queries.get(), 1);

    let d1 = tracker.try_reserve_residency_with(
        t0 + Duration::from_millis(1),
        16 * MB,
        local_cfg,
        false,
        || unreachable!("cached 7370 MB with zero in_flight must allow without extra query"),
    );
    assert_eq!(d1, CheckDecision::Allow);
    assert_eq!(tracker.in_flight_bytes(), 0);

    // Post-alloc note_alloc(16 MB) bumps cached estimate to 7386 MB, forcing a confirmation query
    // when the next 16 MB would cross 7400 MB.
    tracker.note_alloc(16 * MB);
    let d2 = tracker.try_reserve_residency_with(
        t0 + Duration::from_millis(2),
        16 * MB,
        local_cfg,
        false,
        || {
            queries.set(queries.get() + 1);
            Some(MemorySample::local_only(7386 * MB))
        },
    );
    assert!(matches!(
        d2,
        CheckDecision::Refuse {
            reason: RefusalReason::Local { local_usage, local_budget },
            ..
        } if local_usage == 7386 * MB && local_budget == 7400 * MB
    ));
    assert_eq!(queries.get(), 2);
    assert_eq!(tracker.in_flight_bytes(), 0);
}

#[test]
fn budget_reservation_kill_switch_falls_back_to_check_plus_note_alloc() {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::Arc;

    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    let usage = Arc::new(AtomicU64::new(7370 * MB));
    let queries = Arc::new(AtomicUsize::new(0));
    let _hook = set_test_residency_reclaim_hook(|_, before, _| Some(before));
    let uq = Arc::clone(&usage);
    let qq = Arc::clone(&queries);
    let _budget = set_test_local_budget(
        Some(7400 * MB),
        Some(Box::new(move || {
            qq.fetch_add(1, Ordering::AcqRel);
            Some(uq.load(Ordering::Acquire))
        })),
    );
    let _prereserve_off = set_test_prereserve_enabled(false);

    // 1. With UCL_LOCAL_BUDGET_PRERESERVE=0, two overlapping 16 MB reservations both succeed and
    //    leave in_flight_bytes == 0 (legacy check behavior).
    let r1 = unsafe { reserve_local_budget(&dev, 16 * MB) }.expect("first 16 MB allowed");
    assert_eq!(local_budget_in_flight_bytes_for_test(), 0);
    assert_eq!(queries.load(Ordering::Acquire), 1);

    let r2 = unsafe { reserve_local_budget(&dev, 16 * MB) }
        .expect("kill switch must allow overlapping check before commit");
    assert_eq!(local_budget_in_flight_bytes_for_test(), 0);
    assert_eq!(queries.load(Ordering::Acquire), 1);

    // 2. Dropping uncommitted r1 does not modify in_flight_bytes or cached usage.
    drop(r1);
    assert_eq!(local_budget_in_flight_bytes_for_test(), 0);

    // 3. Committing r2 still runs legacy note_alloc(16 MB), advancing cached usage to 7386 MB so
    //    the next 16 MB triggers a confirmation DXGI query and refuses cleanly.
    r2.commit(16 * MB);
    assert_eq!(local_budget_in_flight_bytes_for_test(), 0);
    usage.store(7386 * MB, Ordering::Release);
    let done_before = test_local_reclaim_finished_count();
    let err = unsafe { reserve_local_budget(&dev, 16 * MB) }
        .err()
        .expect("post-alloc note_alloc must trigger confirmation query and refuse at 7386 + 16 > 7400");
    assert_eq!(queries.load(Ordering::Acquire), 2, "commit must have called note_alloc to force confirmation query");
    assert!(matches!(
        err.reason,
        RefusalReason::Local { local_usage, local_budget }
            if local_usage == 7386 * MB && local_budget == 7400 * MB
    ));
    wait_for_test_local_reclaim_finish(done_before, Duration::from_secs(5));
    reset_global_local_budget_for_test();
}

#[test]
fn concurrent_commit_during_off_lock_dxgi_query_blocks_stale_sample_overshoot() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    // Simulate a concurrent thread committing 64 MB via `note_local_budget_fallback_committed` while our
    // off-lock DXGI query is in flight returning a stale pre-commit reading (7350 MB).
    // Adding `concurrent_committed` (64 MB) projects usage to 7414 + 16 = 7430 > 7400 -> Refuse.
    let committed_once = Arc::new(AtomicBool::new(false));
    let committed_flag = Arc::clone(&committed_once);
    let _hook = set_test_residency_reclaim_hook(|_, before, _| Some(before));
    let _budget = set_test_local_budget(
        Some(7400 * MB),
        Some(Box::new(move || {
            if !committed_flag.swap(true, Ordering::AcqRel) {
                note_local_budget_fallback_committed(64 * MB);
            }
            Some(7350 * MB)
        })),
    );

    let done_before = test_local_reclaim_finished_count();
    let err = unsafe { reserve_local_budget(&dev, 16 * MB) }
        .err()
        .expect("stale 7350 MB DXGI sample plus 64 MB concurrent commit must refuse 16 MB against 7400 MB");
    assert!(
        matches!(
            err.reason,
            RefusalReason::Local { local_usage, local_budget }
                if local_usage == 7414 * MB && local_budget == 7400 * MB
        ),
        "expected Local refusal at 7350 + 64 = 7414 MB, got {:?}",
        err.reason
    );
    assert_eq!(local_budget_in_flight_bytes_for_test(), 0);
    wait_for_test_local_reclaim_finish(done_before, Duration::from_secs(5));
    reset_global_local_budget_for_test();
}

#[test]
fn hard_vram_reclaim_env_parsing_and_disable_toggle() {
    assert!(parse_hard_reclaim_enabled(None), "default must enable hard VRAM reclaim");
    assert!(parse_hard_reclaim_enabled(Some("")));
    assert!(parse_hard_reclaim_enabled(Some("   ")));
    assert!(parse_hard_reclaim_enabled(Some("1")));
    assert!(parse_hard_reclaim_enabled(Some("true")));
    assert!(parse_hard_reclaim_enabled(Some("ON")));
    assert!(!parse_hard_reclaim_enabled(Some("0")));
    assert!(!parse_hard_reclaim_enabled(Some(" false ")));
    assert!(!parse_hard_reclaim_enabled(Some("OFF")));

    let cfg = BudgetConfig {
        local_bytes: Some(7400 * MB),
        local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB),
    };
    let severe = MemorySample {
        local_usage: 7086 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 5534 * MB,
        non_local_os_budget: 7395 * MB,
    };
    assert_eq!(
        evaluate_hard_pressure(severe, cfg, true),
        HardPressureLevel::Both,
        "over OS local budget and near OS total budget must report Both when enabled"
    );
    assert_eq!(
        evaluate_hard_pressure(severe, cfg, false),
        HardPressureLevel::None,
        "UCL_HARD_VRAM_RECLAIM=0 must completely disable hard pressure classification"
    );
}

#[test]
fn hard_pressure_boundaries_local_over_os_budget_and_proactive_total_margin() {
    let default_cfg = BudgetConfig {
        local_bytes: Some(7400 * MB),
        local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB),
    };
    assert_eq!(proactive_total_margin_bytes(BudgetConfig::disabled()), PROACTIVE_TOTAL_MARGIN_BYTES);
    assert_eq!(proactive_total_margin_bytes(default_cfg), 768 * MB);
    assert_eq!(
        proactive_total_margin_bytes(BudgetConfig {
            local_bytes: None,
            local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(128 * MB),
        }),
        PROACTIVE_TOTAL_MARGIN_BYTES,
        "small headroom must still keep at least 768 MiB proactive margin"
    );
    assert_eq!(
        proactive_total_margin_bytes(BudgetConfig {
            local_bytes: None,
            local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(1024 * MB),
        }),
        1024 * MB + PROACTIVE_EXTRA_HEADROOM_BYTES,
        "large headroom must engage 256 MiB ahead of configured ceiling"
    );

    // Exact 6 GiB discrete GPU OS budgets: 5226 MB local + 7395 MB non-local = 12621 MB total.
    // Proactive threshold = 12621 - 768 = 11853 MB (256 MB ahead of 12109 MB ceiling).
    let make = |local: u64, nl: u64| MemorySample {
        local_usage: local,
        local_os_budget: 5226 * MB,
        non_local_usage: nl,
        non_local_os_budget: 7395 * MB,
    };
    // Exact local OS budget boundary (<= is healthy; +1 byte crosses).
    assert_eq!(evaluate_hard_pressure(make(5226 * MB, 4000 * MB), default_cfg, true), HardPressureLevel::None);
    assert_eq!(
        evaluate_hard_pressure(make(5226 * MB + 1, 4000 * MB), default_cfg, true),
        HardPressureLevel::LocalOverOsBudget
    );

    // Exact proactive total boundary (11853 MB - 1 is healthy; 11853 MB triggers TotalNearOsBudget).
    assert_eq!(
        evaluate_hard_pressure(make(5000 * MB, 6853 * MB - 1), default_cfg, true),
        HardPressureLevel::None
    );
    assert_eq!(
        evaluate_hard_pressure(make(5000 * MB, 6853 * MB), default_cfg, true),
        HardPressureLevel::TotalNearOsBudget
    );

    // Both local > OS local budget AND total >= proactive threshold.
    assert_eq!(
        evaluate_hard_pressure(make(7086 * MB, 5534 * MB), default_cfg, true),
        HardPressureLevel::Both
    );

    // Missing OS budgets (synthetic tests or Wine non-local == 0).
    assert_eq!(
        evaluate_hard_pressure(MemorySample::local_only(9000 * MB), default_cfg, true),
        HardPressureLevel::None,
        "zero local_os_budget must not trigger spurious hard pressure"
    );
    let wine_sample = MemorySample {
        local_usage: 5000 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 0,
        non_local_os_budget: 0,
    };
    assert_eq!(
        evaluate_hard_pressure(wine_sample, default_cfg, true),
        HardPressureLevel::None,
        "zero non_local_os_budget must not trigger spurious TotalNearOsBudget"
    );
    let wine_over = MemorySample { local_usage: 5300 * MB, ..wine_sample };
    assert_eq!(
        evaluate_hard_pressure(wine_over, default_cfg, true),
        HardPressureLevel::LocalOverOsBudget
    );
}

#[test]
fn finish_reclaim_sample_since_and_apply_poll_sample_since_preserve_concurrent_commits() {
    let mut tracker = LocalBudgetTracker::new();
    let t0 = Instant::now();
    let cfg = BudgetConfig::local_only(7400 * MB);
    let heap = 16 * MB;

    // Initial refusal at 7450 MB.
    let d0 = tracker.check(t0, heap, 7400 * MB, || Some(7450 * MB));
    assert!(matches!(d0, CheckDecision::Refuse { request_reclaim: true, .. }));

    // Simulate a concurrent thread committing 64 MB via note_alloc while post-reclaim DXGI query
    // was in flight returning a stale pre-commit 7360 MB reading.
    // Effective usage = 7360 + 64 = 7424 MB (> 7400 MB):
    // - freed bytes must be 7450 - 7424 = 26 MB (not overstated as 90 MB);
    // - reclaim cooldown must stay ARMED (reclaim_blocked_at = Some) because 7424 + 16 > 7400!
    let seq_before = 0u64;
    tracker.note_alloc(64 * MB);
    let (freed, effective_after) = tracker.finish_reclaim_sample_since(
        t0 + Duration::from_millis(50),
        MemorySample::local_only(7450 * MB),
        heap,
        cfg,
        RefusalReason::Local { local_usage: 7450 * MB, local_budget: 7400 * MB },
        Some(MemorySample::local_only(7360 * MB)),
        seq_before,
    );
    assert_eq!(freed, 26 * MB, "concurrent 64 MB commit must reduce reported freed bytes");
    assert_eq!(effective_after.unwrap().local_usage, 7424 * MB);

    // Immediate subsequent check inside cooldown must NOT re-trigger reclaim because cooldown stayed armed.
    let d1 = tracker.check(t0 + Duration::from_millis(60), heap, 7400 * MB, || Some(7424 * MB));
    assert!(matches!(d1, CheckDecision::Refuse { request_reclaim: false, .. }));

    // Similarly, apply_poll_sample_since must project concurrent commits onto the poll sample so
    // worker poll retries cannot prematurely open on a stale reading.
    let poll_seq_before = 64 * MB;
    tracker.note_alloc(32 * MB);
    let polled = tracker
        .apply_poll_sample_since(
            t0 + Duration::from_millis(200),
            Some(MemorySample::local_only(7370 * MB)),
            poll_seq_before,
        )
        .expect("poll sample");
    assert_eq!(polled.local_usage, 7402 * MB, "concurrent 32 MB commit must project onto poll sample");
}

#[test]
fn hard_reclaim_status_line_and_observe_segments_telemetry() {
    assert_eq!(
        format_hard_reclaim_status_line(HardPressureLevel::Both, HardReclaimSnapshot::default(), false),
        None,
        "disabled hard reclaim must emit no status line"
    );
    assert_eq!(
        format_hard_reclaim_status_line(HardPressureLevel::None, HardReclaimSnapshot::default(), true),
        None,
        "idle zero-activity hard reclaim must stay quiet"
    );
    let snap = HardReclaimSnapshot {
        triggers: 5,
        pool_arena_heaps_bytes: 128 * MB,
        view_at_count: 1024,
        view_at_bytes: 64 * MB,
        sparse_bytes: 32 * MB,
        staging_bytes: 96 * MB,
    };
    let line = format_hard_reclaim_status_line(HardPressureLevel::Both, snap, true).expect("active status line");
    assert!(line.contains("hard VRAM reclaim (local+total-pressure)"), "got: {line}");
    assert!(line.contains("triggers 5"), "got: {line}");
    assert!(line.contains("pool/arena heaps 128 MB"), "got: {line}");
    assert!(line.contains("view-at 1024 (64 MB)"), "got: {line}");
    assert!(line.contains("sparse 32 MB"), "got: {line}");
    assert!(line.contains("staging/transient 96 MB"), "got: {line}");

    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();
    {
        let _on = set_test_hard_reclaim_enabled(true);
        assert!(!hard_reclaim_active());
        let active = observe_vram_segments(
            Some(Segment { usage: 6000 * MB, budget: 5226 * MB }),
            Some(Segment { usage: 4000 * MB, budget: 7395 * MB }),
        );
        assert!(active);
        assert!(hard_reclaim_active());
        record_hard_reclaim(true, 32 * MB, 12, 8 * MB, 16 * MB, 24 * MB);
        let s = hard_reclaim_snapshot();
        assert_eq!(s.triggers, 1);
        assert_eq!(s.pool_arena_heaps_bytes, 32 * MB);
        assert_eq!(s.view_at_count, 12);
        assert_eq!(s.view_at_bytes, 8 * MB);
        assert_eq!(s.sparse_bytes, 16 * MB);
        assert_eq!(s.staging_bytes, 24 * MB);
        assert!(hard_reclaim_status_line().is_some());

        // Dropping back under both OS budgets clears active hard pressure while keeping cumulative stats.
        let still = observe_vram_segments(
            Some(Segment { usage: 4000 * MB, budget: 5226 * MB }),
            Some(Segment { usage: 4000 * MB, budget: 7395 * MB }),
        );
        assert!(!still);
        assert!(!hard_reclaim_active());
    }
    {
        let _off = set_test_hard_reclaim_enabled(false);
        let active_off = observe_vram_segments(
            Some(Segment { usage: 7000 * MB, budget: 5226 * MB }),
            Some(Segment { usage: 5500 * MB, budget: 7395 * MB }),
        );
        assert!(!active_off, "UCL_HARD_VRAM_RECLAIM=0 must prevent activation");
        assert!(!hard_reclaim_active());
        assert_eq!(hard_reclaim_status_line(), None);

        // Even with a thread-local pressure level override, UCL_HARD_VRAM_RECLAIM=0 keeps it off.
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::Both);
        assert!(!hard_reclaim_active());
    }
    {
        let _on = set_test_hard_reclaim_enabled(true);
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::TotalNearOsBudget);
        assert!(hard_reclaim_active());
    }
    assert!(!hard_reclaim_active(), "dropping thread-local pressure guard must restore inactive state");
    reset_global_local_budget_for_test();
}

#[test]
fn default_coverage_and_l0_fallback_policy_and_kill_switches() {
    use crate::hle::d3d12x::vram::local_budget::{
        is_cold_l0_eligible, parse_all_default_enabled, parse_l0_fallback_enabled,
        should_use_l0_fallback, total_residency_fits,
    };

    assert!(parse_all_default_enabled(None));
    assert!(parse_all_default_enabled(Some("")));
    assert!(parse_all_default_enabled(Some("1")));
    assert!(parse_all_default_enabled(Some("true")));
    assert!(!parse_all_default_enabled(Some("0")));
    assert!(!parse_all_default_enabled(Some(" false ")));
    assert!(!parse_all_default_enabled(Some("OFF")));

    assert!(parse_l0_fallback_enabled(None));
    assert!(parse_l0_fallback_enabled(Some("")));
    assert!(parse_l0_fallback_enabled(Some("1")));
    assert!(!parse_l0_fallback_enabled(Some("0")));
    assert!(!parse_l0_fallback_enabled(Some("False")));
    assert!(!parse_l0_fallback_enabled(Some(" off ")));

    // Only cold sampled textures (!buffer, no RT/DS/UAV) are L0-eligible.
    assert!(is_cold_l0_eligible(false, D3D12_RESOURCE_FLAG_NONE));
    assert!(!is_cold_l0_eligible(true, D3D12_RESOURCE_FLAG_NONE));
    assert!(!is_cold_l0_eligible(false, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET));
    assert!(!is_cold_l0_eligible(false, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL));
    assert!(!is_cold_l0_eligible(false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));

    // OS total residency ceiling boundary: 5226 + 7395 - 512 = 12109 MB.
    let cfg = BudgetConfig {
        local_bytes: Some(5000 * MB),
        local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB),
    };
    let sample = MemorySample {
        local_usage: 5100 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 6900 * MB,
        non_local_os_budget: 7395 * MB,
    };
    // 5100 + 6900 + 9 + 100 = 12109 MB (exact boundary fits; +1 overflows).
    assert!(total_residency_fits(sample, 9 * MB, 100 * MB, cfg));
    assert!(!total_residency_fits(sample, 9 * MB, 100 * MB + 1, cfg));
    assert!(total_residency_fits(sample, 9 * MB, 100 * MB + 1, BudgetConfig::local_only(5000 * MB)));

    // Every single guard bit in should_use_l0_fallback must be necessary.
    assert!(should_use_l0_fallback(true, true, true, false, false, D3D12_RESOURCE_FLAG_NONE, true));
    assert!(!should_use_l0_fallback(false, true, true, false, false, D3D12_RESOURCE_FLAG_NONE, true));
    assert!(!should_use_l0_fallback(true, false, true, false, false, D3D12_RESOURCE_FLAG_NONE, true));
    assert!(!should_use_l0_fallback(true, true, false, false, false, D3D12_RESOURCE_FLAG_NONE, true));
    assert!(!should_use_l0_fallback(true, true, true, true, false, D3D12_RESOURCE_FLAG_NONE, true));
    assert!(!should_use_l0_fallback(true, true, true, false, true, D3D12_RESOURCE_FLAG_NONE, true));
    assert!(!should_use_l0_fallback(true, true, true, false, false, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, true));
    assert!(!should_use_l0_fallback(true, true, true, false, false, D3D12_RESOURCE_FLAG_NONE, false));
}

#[test]
fn tracker_note_fallback_l0_updates_non_local_and_note_default_alloc_wakes_reclaim() {
    let mut tracker = LocalBudgetTracker::new();
    let t0 = Instant::now();
    let cfg = BudgetConfig {
        local_bytes: Some(5000 * MB),
        local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB),
    };
    let base = MemorySample {
        local_usage: 4950 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 2000 * MB,
        non_local_os_budget: 7395 * MB,
    };
    assert_eq!(tracker.check_residency(t0, 16 * MB, cfg, || Some(base)), CheckDecision::Allow);

    // L0 fallback must NOT inflate local_usage (4950 + 16 MB still fits in 5000 MB),
    // must increment non_local_usage, and must appear on status_line.
    tracker.note_fallback_l0(64 * MB);
    assert_eq!(
        tracker.check_residency(t0 + Duration::from_millis(5), 16 * MB, cfg, || Some(base)),
        CheckDecision::Allow,
        "L0 fallback must not charge local_usage"
    );
    let line = tracker.status_line(cfg, None, None).expect("status line");
    assert!(line.contains("non-local 2064 MB"), "expected non-local 2064 MB, got: {line}");
    assert!(line.contains(", l0 1 / 64 MB"), "expected l0 counter on status_line, got: {line}");

    // Non-failing DEFAULT alloc below ceiling updates local_usage without triggering reclaim.
    assert!(tracker.note_default_alloc_and_check(t0 + Duration::from_millis(6), 20 * MB, cfg, false).is_none());
    // Crossing local ceiling triggers reclaim request once (and suppresses duplicate while pending).
    let wake = tracker
        .note_default_alloc_and_check(t0 + Duration::from_millis(7), 60 * MB, cfg, false)
        .expect("crossing local ceiling via note_default_alloc must request reclaim");
    assert!(matches!(wake.1, RefusalReason::Local { .. }), "got {:?}", wake.1);
    assert!(
        tracker.note_default_alloc_and_check(t0 + Duration::from_millis(8), 16 * MB, cfg, false).is_none(),
        "reclaim_pending must prevent duplicate wake"
    );
}

#[test]
fn fallback_heap_properties_and_arena_budget_gate_on_real_device() {
    use crate::hle::d3d12x::real::native_create_committed_resource_in;
    use crate::hle::d3d12x::vram::{
        fallback_heap_properties, note_local_budget_default_alloc, note_local_budget_fallback_l0,
        set_test_local_budget_all_default_enabled, set_test_local_budget_device_uma,
        set_test_local_budget_l0_fallback_enabled, take_budget_refused_place,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    let cfg = BudgetConfig {
        local_bytes: Some(5000 * MB),
        local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB),
    };
    let over_local_only = MemorySample {
        local_usage: 5100 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 2000 * MB,
        non_local_os_budget: 7395 * MB,
    };
    let _hook = set_test_residency_reclaim_hook(|_, before, _| Some(before));
    let _budget = set_test_residency_budget(cfg, Some(Box::new(move || Some(over_local_only))));
    let _all_def = set_test_local_budget_all_default_enabled(true);
    let _l0_on = set_test_local_budget_l0_fallback_enabled(true);

    // 1) arena_heap_with_budget(enforce_budget=true) returns RefusedBudget without touching TLS.
    let done0 = test_local_reclaim_finished_count();
    let _ = take_budget_refused_place();
    let refused_arena = unsafe { arena_heap_with_budget(&dev, 0x1000_0000, 64 << 10, 64 << 10, true) };
    assert!(
        matches!(refused_arena, ArenaHeapOutcome::RefusedBudget),
        "initial arena attempt must return RefusedBudget so caller reclaims first"
    );
    assert!(
        !take_budget_refused_place(),
        "arena_heap_with_budget must not leak BUDGET_REFUSED_PLACE TLS before caller decides fallthrough"
    );
    wait_for_test_local_reclaim_finish(done0, Duration::from_secs(5));

    // 2) Post-reclaim retry (enforce_budget=false) keeps RT/DS/UAV arena on DEFAULT and accounts fallback_arena once.
    let retry_arena = unsafe { arena_heap_with_budget(&dev, 0x1000_0000, 64 << 10, 64 << 10, false) };
    assert!(
        matches!(retry_arena, ArenaHeapOutcome::Created(_)),
        "post-reclaim RT/DS/UAV arena retry must succeed on DEFAULT"
    );
    drop(retry_arena);
    let status = local_budget_status_line(None, None).expect("status line");
    assert!(status.contains("arena 1 / 0 MB"), "expected fallback_arena count=1, got: {status}");

    // 3) fallback_heap_properties: discrete cold sampled texture -> CUSTOM(L0), hot RT/DS/UAV/buffer -> DEFAULT.
    {
        let _discrete = set_test_local_budget_device_uma(false);
        let (props, used_l0, total_over) =
            unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 4 * MB) };
        assert!(used_l0 && !total_over);
        assert_eq!(props.Type, D3D12_HEAP_TYPE_CUSTOM);
        assert_eq!(props.MemoryPoolPreference, D3D12_MEMORY_POOL_L0);

        // Verify real D3D12 committed Texture2D creation on CUSTOM(L0) works cleanly when adapter is discrete.
        let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE::default();
        let real_uma = unsafe {
            dev.CheckFeatureSupport(
                D3D12_FEATURE_ARCHITECTURE,
                (&mut arch as *mut D3D12_FEATURE_DATA_ARCHITECTURE).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_ARCHITECTURE>() as u32,
            )
            .is_ok()
                && arch.UMA.as_bool()
        };
        if !real_uma {
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 256,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            };
            let l0_tex = unsafe {
                native_create_committed_resource_in(
                    &dev,
                    &props,
                    &tex_desc,
                    D3D12_RESOURCE_STATE_COMMON.0 as u32,
                )
            }
            .expect("discrete GPU must create cold sampled Texture2D on CUSTOM(L0)");
            drop(l0_tex);
            note_local_budget_fallback_l0(4 * MB);
            let line = local_budget_status_line(None, None).expect("status line");
            assert!(line.contains(", l0 1 / 4 MB"), "got: {line}");
        }

        // RT/DS/UAV and buffers MUST NEVER be placed on L0.
        for (is_buf, fl) in [
            (true, D3D12_RESOURCE_FLAG_NONE),
            (false, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
            (false, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL),
            (false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
        ] {
            let (p, l0, _) = unsafe { fallback_heap_properties(&dev, true, is_buf, fl, 4 * MB) };
            assert!(!l0, "hot resource ({is_buf}, {fl:?}) must never use L0");
            assert_eq!(p.Type, D3D12_HEAP_TYPE_DEFAULT);
        }

        // Kill switch UCL_LOCAL_BUDGET_L0_FALLBACK=0 keeps cold textures on DEFAULT.
        let _l0_off = set_test_local_budget_l0_fallback_enabled(false);
        let (p_off, l0_off, _) =
            unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 4 * MB) };
        assert!(!l0_off);
        assert_eq!(p_off.Type, D3D12_HEAP_TYPE_DEFAULT);
    }

    // 4) UMA adapter never selects CUSTOM(L0).
    {
        let _uma = set_test_local_budget_device_uma(true);
        let (p_uma, l0_uma, _) =
            unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 4 * MB) };
        assert!(!l0_uma);
        assert_eq!(p_uma.Type, D3D12_HEAP_TYPE_DEFAULT);
    }

    // 5) Kill switch UCL_LOCAL_BUDGET_ALL_DEFAULT=0 bypasses arena_heap gate.
    {
        let _all_off = set_test_local_budget_all_default_enabled(false);
        let bypassed = unsafe { arena_heap_with_budget(&dev, 0x2000_0000, 64 << 10, 64 << 10, true) };
        assert!(
            matches!(bypassed, ArenaHeapOutcome::Created(_)),
            "UCL_LOCAL_BUDGET_ALL_DEFAULT=0 must bypass arena gate"
        );
        drop(bypassed);
    }

    // 6) OS total residency ceiling exceeded withholds L0 and flags total_over=true.
    drop(_budget);
    reset_global_local_budget_for_test();
    let over_total = MemorySample {
        local_usage: 5100 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 7050 * MB,
        non_local_os_budget: 7395 * MB,
    };
    let _budget_total = set_test_residency_budget(cfg, Some(Box::new(move || Some(over_total))));
    let _ = unsafe { reserve_local_budget(&dev, 4 * MB) }; // populate cached sample
    {
        let _discrete = set_test_local_budget_device_uma(false);
        let (p_tot, l0_tot, tot_over) =
            unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 4 * MB) };
        assert!(!l0_tot && tot_over, "over OS total ceiling must withhold L0 and set total_over");
        assert_eq!(p_tot.Type, D3D12_HEAP_TYPE_DEFAULT);
    }

    // 7) Synchronous `reclaim_under_pressure` invalidates the 100 ms DXGI cache so immediate
    //    `< 100 ms` retries observe freed VRAM instead of the stale pre-reclaim sample.
    drop(_budget_total);
    reset_global_local_budget_for_test();
    let freed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let freed_q = std::sync::Arc::clone(&freed);
    let _budget_inv = set_test_residency_budget(
        cfg,
        Some(Box::new(move || {
            let local_usage = if freed_q.load(std::sync::atomic::Ordering::Acquire) {
                4800 * MB
            } else {
                5100 * MB
            };
            Some(MemorySample {
                local_usage,
                local_os_budget: 5226 * MB,
                non_local_usage: 2000 * MB,
                non_local_os_budget: 7395 * MB,
            })
        })),
    );
    let done_inv = test_local_reclaim_finished_count();
    assert!(unsafe { reserve_local_budget(&dev, 16 * MB) }.is_err(), "pre-reclaim 5100 MB must refuse");
    wait_for_test_local_reclaim_finish(done_inv, Duration::from_secs(5));
    freed.store(true, std::sync::atomic::Ordering::Release);
    // Without invalidate_cache(), within 100 ms CACHE_TTL reserve() still sees cached 5100 MB.
    assert!(
        unsafe { reserve_local_budget(&dev, 16 * MB) }.is_err(),
        "before invalidate_cache, cached 5100 MB reading should still refuse within 100 ms"
    );
    // Synchronous reclaim_under_pressure invalidates TRACKER.cached -> immediate retry succeeds!
    unsafe { reclaim_under_pressure(&dev, dev.as_raw() as usize) };
    let post_reclaim = unsafe { reserve_local_budget(&dev, 16 * MB) }
        .expect("after synchronous reclaim_under_pressure cache invalidation, immediate retry must see 4800 MB and allow");
    post_reclaim.commit(16 * MB);

    // 8) note_local_budget_default_alloc accounts bytes and wakes async reclaim when crossing ceiling.
    drop(_budget_inv);
    reset_global_local_budget_for_test();
    let under_local = MemorySample {
        local_usage: 4980 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 2000 * MB,
        non_local_os_budget: 7395 * MB,
    };
    let _budget_note = set_test_residency_budget(cfg, Some(Box::new(move || Some(under_local))));
    let ok = unsafe { reserve_local_budget(&dev, 4 * MB) }.expect("4980 + 4 <= 5000");
    ok.commit(4 * MB);
    let done_note = test_local_reclaim_finished_count();
    unsafe { note_local_budget_default_alloc(&dev, 32 * MB) };
    wait_for_test_local_reclaim_finish(done_note, Duration::from_secs(5));
    reset_global_local_budget_for_test();
}

#[test]
fn arenas_insert_or_take_existing_returns_race_loser_for_unlocked_drop() {
    let mut arenas: Arenas<u32> = Arenas::new();
    let ((h1, off1, id1), loser1) = arenas.insert_or_take_existing(1, 0x1000_0000, 0x10000, 0x10000, 0x10000, 101);
    assert_eq!((h1, off1, loser1), (101, 0, None));
    // A second thread inserting a fitting candidate at the same VA gets the existing arena and its
    // own unused candidate back so it can drop it outside `ARENAS.lock()`.
    let ((h2, off2, id2), loser2) = arenas.insert_or_take_existing(1, 0x1000_0000, 0x10000, 0x10000, 0x10000, 202);
    assert_eq!((h2, off2, id2, loser2), (101, 0, id1, Some(202)));
    assert_eq!(arenas.bytes_for(1), 0x10000);
}

#[test]
fn vram_place_arena_retry_does_not_leak_tls_or_double_count_fallback_arena() {
    use crate::hle::d3d12x::vram::{
        set_test_local_budget_all_default_enabled, take_budget_refused_place,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();
    unsafe {
        crate::hle::d3d12x::real::adopt(dev.as_raw(), crate::hle::d3d12x::real::Kind::Device);
    }

    let cfg = BudgetConfig {
        local_bytes: Some(5000 * MB),
        local_os_margin_bytes: None, local_os_margin_auto: false, total_headroom_bytes: Some(512 * MB),
    };
    let over_local = MemorySample {
        local_usage: 5100 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 2000 * MB,
        non_local_os_budget: 7395 * MB,
    };
    let _hook = set_test_residency_reclaim_hook(|_, before, _| Some(before));
    let _budget = set_test_residency_budget(cfg, Some(Box::new(move || Some(over_local))));
    let _all_def = set_test_local_budget_all_default_enabled(true);
    let _ = take_budget_refused_place();

    // 1D render target deterministically bypasses `place_on_pages` (`placement.rs` rejects
    // `TEXTURE1D` unconditionally) and forces the arena path regardless of warm spare tiles
    // left in global `PAGES` by earlier tests (whereas 4x MSAA 2D RTs are reservable on Tier 3).
    let arena_rt = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        Width: 64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let iid = ID3D12Resource::IID;
    let va = 0x3900_0000usize;
    let mut raw1: *mut c_void = std::ptr::null_mut();
    let hr1 = unsafe {
        place(
            dev.as_raw(),
            va,
            &arena_rt,
            D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32,
            std::ptr::null(),
            None,
            &iid as *const _ as *const windows_sys::core::GUID,
            &mut raw1,
        )
    };
    assert!(hr1.is_some_and(|h| h >= 0) && !raw1.is_null(), "arena retry must succeed for 1D RT");
    assert!(
        !take_budget_refused_place(),
        "successful vram::place arena retry must NOT leave stale BUDGET_REFUSED_PLACE TLS set"
    );
    let s1 = local_budget_status_line(None, None).expect("status line");
    assert!(
        s1.contains("arena 1 / "),
        "newly created over-budget arena must count ONCE in fallback_arena, got: {s1}"
    );

    // Second placement at the exact same VA reuses the existing arena -> ZERO extra fallback_arena count!
    let mut raw2: *mut c_void = std::ptr::null_mut();
    let hr2 = unsafe {
        place(
            dev.as_raw(),
            va,
            &arena_rt,
            D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32,
            std::ptr::null(),
            None,
            &iid as *const _ as *const windows_sys::core::GUID,
            &mut raw2,
        )
    };
    assert!(hr2.is_some_and(|h| h >= 0) && !raw2.is_null(), "second placement must reuse existing arena");
    assert!(!take_budget_refused_place(), "reused arena must leave TLS clean");
    let s2 = local_budget_status_line(None, None).expect("status line");
    assert!(
        s2.contains("arena 1 / "),
        "reused existing arena must NOT increment fallback_arena again, got: {s2}"
    );

    unsafe {
        let r1 = ID3D12Resource::from_raw(raw1);
        let r2 = ID3D12Resource::from_raw(raw2);
        forget(r1.as_raw() as usize);
        forget(r2.as_raw() as usize);
        drop(r1);
        drop(r2);
    }
    reset_global_local_budget_for_test();
}

#[test]
fn auto_local_budget_dynamic_os_clamp_and_soft_l0_spill() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    };

    assert!(parse_local_budget_auto(Some("auto")));
    assert!(parse_local_budget_auto(Some("  AUTO \t")));
    assert!(!parse_local_budget_auto(Some("5000")));
    assert!(!parse_local_budget_auto(None));
    assert_eq!(parse_soft_l0_margin(None), Some(DEFAULT_SOFT_L0_MARGIN_BYTES));
    assert_eq!(parse_soft_l0_margin(Some("0")), None);
    assert_eq!(parse_soft_l0_margin(Some("256")), Some(256 * MB));

    let auto_cfg = resolve_config_with_os_margin(Some("auto"), None, None);
    assert_eq!(
        auto_cfg,
        BudgetConfig {
            local_bytes: None,
            local_os_margin_bytes: Some(DEFAULT_LOCAL_OS_MARGIN_BYTES),
            local_os_margin_auto: true,
            total_headroom_bytes: Some(512 * MB),
        }
    );
    assert!(auto_cfg.is_active());

    // On a tight-VRAM GPU (<= 6 GiB, e.g. 5226 MB OS budget), `auto` uses 256 MB margin (4970 MB ceiling).
    let sample_5226 = MemorySample {
        local_usage: 4930 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 2000 * MB,
        non_local_os_budget: 7395 * MB,
    };
    assert_eq!(effective_local_ceiling(sample_5226, auto_cfg), Some((5226 - 256) * MB));
    assert_eq!(check_ceilings(sample_5226, 32 * MB, auto_cfg), None);
    assert!(matches!(
        check_ceilings(sample_5226, 64 * MB, auto_cfg),
        Some(RefusalReason::Local { local_budget, .. }) if local_budget == (5226 - 256) * MB
    ));

    // On > 6 GiB GPUs (e.g. 8192 MB OS budget), `auto` keeps the standard 192 MB margin (8000 MB).
    let sample_8192 = MemorySample { local_usage: 7900 * MB, local_os_budget: 8192 * MB, ..sample_5226 };
    assert_eq!(effective_local_ceiling(sample_8192, auto_cfg), Some((8192 - 192) * MB));

    let sample_4800 = MemorySample { local_usage: 4536 * MB, local_os_budget: 4800 * MB, ..sample_5226 };
    assert_eq!(effective_local_ceiling(sample_4800, auto_cfg), Some((4800 - 256) * MB));
    assert!(matches!(
        check_ceilings(sample_4800, 16 * MB, auto_cfg),
        Some(RefusalReason::Local { local_budget, .. }) if local_budget == (4800 - 256) * MB
    ));

    // Explicit UCL_LOCAL_OS_MARGIN_MB=192 overrides tight-VRAM auto scaling even on 5226 MB.
    let clamped_cfg = resolve_config_with_os_margin(Some("6500"), None, Some("192"));
    assert_eq!(effective_local_ceiling(sample_5226, clamped_cfg), Some((5226 - 192) * MB));
    let low_explicit_cfg = resolve_config_with_os_margin(Some("4500"), None, Some("192"));
    assert_eq!(effective_local_ceiling(sample_5226, low_explicit_cfg), Some(4500 * MB));

    let under_soft = MemorySample { local_usage: 4700 * MB, ..sample_5226 };
    let in_soft = MemorySample { local_usage: 4800 * MB, ..sample_5226 };
    let cap = Some(DEFAULT_SOFT_L0_CAP_BYTES);
    let floor = Some(DEFAULT_SOFT_L0_HOST_FLOOR_BYTES);
    let commit_floor = Some(DEFAULT_SOFT_L0_COMMIT_FLOOR_BYTES);
    let healthy_mem = Some(HostMemoryAvail { avail_phys: 600 * MB, avail_commit: 9000 * MB });
    assert!(!should_soft_spill_to_l0(
        under_soft, 0, 16 * MB, auto_cfg, Some(192 * MB), true, false, false, D3D12_RESOURCE_FLAG_NONE, 0, cap, healthy_mem, floor, commit_floor
    ));
    assert!(should_soft_spill_to_l0(
        in_soft, 0, 16 * MB, auto_cfg, Some(192 * MB), true, false, false, D3D12_RESOURCE_FLAG_NONE, 0, cap, healthy_mem, floor, commit_floor
    ));
    assert!(!should_soft_spill_to_l0(
        in_soft, 0, 16 * MB, auto_cfg, None, true, false, false, D3D12_RESOURCE_FLAG_NONE, 0, cap, healthy_mem, floor, commit_floor
    ));
    assert!(!should_soft_spill_to_l0(
        in_soft, 0, 16 * MB, auto_cfg, Some(192 * MB), true, true, false, D3D12_RESOURCE_FLAG_NONE, 0, cap, healthy_mem, floor, commit_floor
    ));
    assert!(!should_soft_spill_to_l0(
        in_soft, 0, 16 * MB, auto_cfg, Some(192 * MB), true, false, true, D3D12_RESOURCE_FLAG_NONE, 0, cap, healthy_mem, floor, commit_floor
    ));
    for hot_flag in [
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    ] {
        assert!(!should_soft_spill_to_l0(
            in_soft, 0, 16 * MB, auto_cfg, Some(192 * MB), true, false, false, hot_flag, 0, cap, healthy_mem, floor, commit_floor
        ));
    }
}

#[test]
fn soft_l0_host_ram_floor_and_live_cap_guard_spills() {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_NONE;

    // Parsers: defaults (256 MB phys floor, 4096 MB commit floor, 512 MB cap), explicit MB, 0 disables.
    assert_eq!(parse_soft_l0_host_floor(None), Some(256 * MB));
    assert_eq!(parse_soft_l0_host_floor(Some("")), Some(256 * MB));
    assert_eq!(parse_soft_l0_host_floor(Some("0")), None);
    assert_eq!(parse_soft_l0_host_floor(Some("512")), Some(512 * MB));
    assert_eq!(parse_soft_l0_host_floor(Some("bogus")), Some(256 * MB));
    assert_eq!(parse_soft_l0_commit_floor(None), Some(4096 * MB));
    assert_eq!(parse_soft_l0_commit_floor(Some("")), Some(4096 * MB));
    assert_eq!(parse_soft_l0_commit_floor(Some("0")), None);
    assert_eq!(parse_soft_l0_commit_floor(Some("2048")), Some(2048 * MB));
    assert_eq!(parse_soft_l0_commit_floor(Some("bogus")), Some(4096 * MB));
    assert_eq!(parse_soft_l0_cap(None), Some(512 * MB));
    assert_eq!(parse_soft_l0_cap(Some("0")), None);
    assert_eq!(parse_soft_l0_cap(Some("256")), Some(256 * MB));

    // Pure host-RAM & commit floor predicates.
    assert!(host_ram_allows_l0(Some(600 * MB), 16 * MB, Some(256 * MB)));
    assert!(host_ram_allows_l0(Some(272 * MB), 16 * MB, Some(256 * MB)));
    assert!(!host_ram_allows_l0(Some(271 * MB), 16 * MB, Some(256 * MB)));
    assert!(host_ram_allows_l0(Some(100 * MB), 16 * MB, None), "disabled floor allows");
    assert!(host_ram_allows_l0(None, 16 * MB, Some(256 * MB)), "unknown OS query fails open");

    let ok_mem = Some(HostMemoryAvail { avail_phys: 600 * MB, avail_commit: 9000 * MB });
    let low_commit = Some(HostMemoryAvail { avail_phys: 600 * MB, avail_commit: 3500 * MB });
    let low_phys = Some(HostMemoryAvail { avail_phys: 200 * MB, avail_commit: 9000 * MB });
    assert!(host_memory_allows_l0(ok_mem, 16 * MB, Some(256 * MB), Some(4096 * MB)));
    assert!(!host_memory_allows_l0(low_commit, 16 * MB, Some(256 * MB), Some(4096 * MB)));
    assert!(!host_memory_allows_l0(low_phys, 16 * MB, Some(256 * MB), Some(4096 * MB)));
    assert!(host_memory_allows_l0(low_commit, 16 * MB, Some(256 * MB), None));

    assert!(soft_l0_cap_allows(496 * MB, 16 * MB, Some(512 * MB)));
    assert!(!soft_l0_cap_allows(497 * MB, 16 * MB, Some(512 * MB)));
    assert!(soft_l0_cap_allows(900 * MB, 16 * MB, None), "disabled cap allows");

    let auto_cfg = resolve_config_with_os_margin(Some("auto"), None, None);
    let in_soft = MemorySample {
        local_usage: 4900 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 2000 * MB,
        non_local_os_budget: 7395 * MB,
    };
    let cap = Some(512 * MB);
    let floor = Some(256 * MB);
    let commit_floor = Some(4096 * MB);

    // Low host phys RAM or low system commit blocks proactive soft L0 spill.
    assert!(!should_soft_spill_to_l0(
        in_soft, 0, 16 * MB, auto_cfg, Some(192 * MB), true, false, false, D3D12_RESOURCE_FLAG_NONE, 0, cap, low_phys, floor, commit_floor
    ));
    assert!(!should_soft_spill_to_l0(
        in_soft, 0, 16 * MB, auto_cfg, Some(192 * MB), true, false, false, D3D12_RESOURCE_FLAG_NONE, 0, cap, low_commit, floor, commit_floor
    ));
    // Reaching the 512 MB live cap blocks proactive soft L0 spill even with healthy host memory.
    assert!(!should_soft_spill_to_l0(
        in_soft, 0, 16 * MB, auto_cfg, Some(192 * MB), true, false, false, D3D12_RESOURCE_FLAG_NONE, 500 * MB, cap, ok_mem, floor, commit_floor
    ));
    // Realistic 16 GiB gameplay headroom (600 MB phys, 9000 MB commit) under 512 MB cap -> allows soft spill.
    assert!(should_soft_spill_to_l0(
        in_soft, 0, 16 * MB, auto_cfg, Some(192 * MB), true, false, false, D3D12_RESOURCE_FLAG_NONE, 496 * MB, cap, ok_mem, floor, commit_floor
    ));

    // Tracker live L0 accounting: tracks live bytes across add/replace/release and reports in status_line.
    let mut tracker = LocalBudgetTracker::new();
    tracker.note_fallback_l0(128 * MB);
    tracker.note_live_l0(0x1000, 128 * MB);
    tracker.note_fallback_l0(64 * MB);
    tracker.note_live_l0(0x2000, 64 * MB);
    assert_eq!(tracker.live_l0_bytes(), 192 * MB);
    let line = tracker
        .status_line(auto_cfg, Some(Segment { usage: 4900 * MB, budget: 5226 * MB }), None)
        .expect("status line");
    assert!(line.contains(", l0 2 / 192 MB (192 MB live)"), "got: {line}");

    // Replacing the same key updates live bytes without leaking; releasing drops live bytes back down.
    tracker.note_live_l0(0x1000, 96 * MB);
    assert_eq!(tracker.live_l0_bytes(), 160 * MB);
    assert_eq!(tracker.release_live_l0(0x1000), 96 * MB);
    assert_eq!(tracker.release_live_l0(0x1000), 0);
    assert_eq!(tracker.live_l0_bytes(), 64 * MB);
    assert_eq!(tracker.release_live_l0(0x2000), 64 * MB);
    assert_eq!(tracker.live_l0_bytes(), 0);
}

#[test]
fn fallback_heap_properties_withholds_l0_below_host_ram_floor() {
    use crate::hle::d3d12x::vram::{
        fallback_heap_properties, set_test_local_budget_device_uma,
        set_test_local_budget_l0_fallback_enabled,
    };

    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    let cfg = BudgetConfig {
        local_bytes: Some(5000 * MB),
        local_os_margin_bytes: None,
        local_os_margin_auto: false,
        total_headroom_bytes: Some(512 * MB),
    };
    let over_local_only = MemorySample {
        local_usage: 5100 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 2000 * MB,
        non_local_os_budget: 7395 * MB,
    };
    let _budget = set_test_residency_budget(cfg, Some(Box::new(move || Some(over_local_only))));
    let _l0_on = set_test_local_budget_l0_fallback_enabled(true);
    let _discrete = set_test_local_budget_device_uma(false);

    // Below 256 MB phys floor -> withholds L0 and flags pressure so callers reclaim first.
    {
        let _low_ram = set_test_host_memory_avail(Some(HostMemoryAvail { avail_phys: 200 * MB, avail_commit: 9000 * MB }));
        let (props, used_l0, pressure) =
            unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 16 * MB) };
        assert!(!used_l0 && pressure, "low host RAM must withhold L0 fallback and request reclaim");
        assert_eq!(props.Type, D3D12_HEAP_TYPE_DEFAULT);
    }
    // Below 4096 MB commit floor -> withholds L0 and flags pressure.
    {
        let _low_commit = set_test_host_memory_avail(Some(HostMemoryAvail { avail_phys: 600 * MB, avail_commit: 3000 * MB }));
        let (props, used_l0, pressure) =
            unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 16 * MB) };
        assert!(!used_l0 && pressure, "low system commit must withhold L0 fallback and request reclaim");
        assert_eq!(props.Type, D3D12_HEAP_TYPE_DEFAULT);
    }
    // Realistic 16 GiB gameplay memory (600 MB phys, 9000 MB commit) -> allows L0 fallback.
    {
        let _ok_ram = set_test_host_memory_avail(Some(HostMemoryAvail { avail_phys: 600 * MB, avail_commit: 9000 * MB }));
        let (props, used_l0, pressure) =
            unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 16 * MB) };
        assert!(used_l0 && !pressure, "healthy host memory must allow L0 fallback");
        assert_eq!(props.Type, D3D12_HEAP_TYPE_CUSTOM);
    }
    // Cap-withheld soft-L0 spill increments `cap` without changing `phys`/`commit`.
    {
        let _ok_ram = set_test_host_memory_avail(Some(HostMemoryAvail { avail_phys: 600 * MB, avail_commit: 9000 * MB }));
        crate::hle::d3d12x::vram::local_budget::note_live_l0(0x9001, 512 * MB);
        let spilled = unsafe {
            crate::hle::d3d12x::vram::local_budget::prefer_soft_l0_for_cold_texture(
                &dev,
                D3D12_RESOURCE_FLAG_NONE,
                16 * MB,
            )
        };
        assert!(!spilled, "hitting 512 MB live cap must withhold proactive soft-L0 spill");
        crate::hle::d3d12x::vram::local_budget::release_live_l0(0x9001);
    }
    let line = local_budget_status_line(Some(local_seg(5100 * MB)), None).expect("status line");
    assert!(
        line.contains(", l0_withheld(phys=1, commit=1, cap=1)"),
        "status line must report exact phys/commit/cap L0 withhold counts: {line}"
    );
}

#[test]
fn hard_total_pressure_hysteresis_requires_256_mb_drop_to_release() {
    use crate::hle::d3d12x::vram::local_budget::{
        evaluate_hard_pressure_with_hysteresis, HARD_TOTAL_HYSTERESIS_BYTES,
    };
    let cfg = BudgetConfig::default();
    // local_os_budget = 5226 MB, non_local_os_budget = 7395 MB -> total_os = 12621 MB;
    // proactive margin = 768 MB -> engage wall = 11853 MB, release wall = 11597 MB.
    let make = |non_local_mb: u64| MemorySample {
        local_usage: 5000 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: non_local_mb * MB,
        non_local_os_budget: 7395 * MB,
    };
    assert_eq!(HARD_TOTAL_HYSTERESIS_BYTES, 256 * MB);
    // Freshly below wall (total 11852 MB) -> None.
    assert_eq!(evaluate_hard_pressure_with_hysteresis(make(6852), cfg, true, false), HardPressureLevel::None);
    // At wall (total 11853 MB) -> engages TotalNearOsBudget.
    assert_eq!(
        evaluate_hard_pressure_with_hysteresis(make(6853), cfg, true, false),
        HardPressureLevel::TotalNearOsBudget
    );
    // Already engaged: 128 MB below wall (total 11725 MB) stays engaged.
    assert_eq!(
        evaluate_hard_pressure_with_hysteresis(make(6725), cfg, true, true),
        HardPressureLevel::TotalNearOsBudget
    );
    // Exactly at wall - 256 MB (total 11597 MB) still stays engaged; 1 MB below releases.
    assert_eq!(
        evaluate_hard_pressure_with_hysteresis(make(6597), cfg, true, true),
        HardPressureLevel::TotalNearOsBudget
    );
    assert_eq!(
        evaluate_hard_pressure_with_hysteresis(make(6596), cfg, true, true),
        HardPressureLevel::None
    );
}

#[test]
fn observe_sample_refreshes_cache_and_enforces_reclaim_cooldown() {
    let mut tracker = LocalBudgetTracker::new();
    let cfg = resolve_config_with_os_margin(Some("auto"), None, None);
    let t0 = Instant::now();
    let stale_low = MemorySample {
        local_usage: 4606 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 2000 * MB,
        non_local_os_budget: 7395 * MB,
    };
    let spike_over = MemorySample {
        local_usage: 5407 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 2000 * MB,
        non_local_os_budget: 7395 * MB,
    };
    let under_after = MemorySample {
        local_usage: 4600 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 2000 * MB,
        non_local_os_budget: 7395 * MB,
    };

    // Seed stale cached sample at 4606 MB (< 5034 MB auto ceiling).
    assert_eq!(
        tracker.check_residency(t0, 4 * MB, cfg, || Some(stale_low)),
        CheckDecision::Allow
    );

    // 1. With suppress_reclaim=true (e.g. no device yet), observe_sample still refreshes cached so
    //    subsequent note_default_alloc_and_check sees real 5407 MB instead of stale 4606 MB.
    assert_eq!(
        tracker.observe_sample_and_check(
            t0 + Duration::from_secs(2),
            spike_over,
            cfg,
            HardPressureLevel::LocalOverOsBudget,
            true,
        ),
        None
    );
    let (before, reason) = tracker
        .note_default_alloc_and_check(t0 + Duration::from_secs(2), 4 * MB, cfg, false)
        .expect("note_default_alloc_and_check must observe refreshed 5407 MB reading");
    assert_eq!(before.local_usage, 5411 * MB);
    assert!(matches!(reason, RefusalReason::Local { .. }));

    // 2. While reclaim_pending is armed, observe_sample refreshes cache without duplicate wake.
    let spike_higher = MemorySample { local_usage: 5600 * MB, ..spike_over };
    assert_eq!(
        tracker.observe_sample_and_check(
            t0 + Duration::from_secs(2),
            spike_higher,
            cfg,
            HardPressureLevel::LocalOverOsBudget,
            false,
        ),
        None
    );

    // 3. After reclaim finishes still over ceiling with low yield (5411 -> 5407 = 4 MB < 8 MB),
    //    zero-yield backoff advances cooldown to 2 s (blocking both 500 ms and 1 s re-wakes).
    let t_done = t0 + Duration::from_secs(3);
    let _ = tracker.finish_reclaim_sample(t_done, before, 1, cfg, reason, Some(spike_over));
    assert_eq!(tracker.zero_yield_streak(), 1);
    assert_eq!(
        tracker.observe_sample_and_check(
            t_done + Duration::from_millis(500),
            spike_over,
            cfg,
            HardPressureLevel::LocalOverOsBudget,
            false,
        ),
        None,
        "observe_sample must enforce RECLAIM_COOLDOWN"
    );
    assert_eq!(
        tracker.observe_sample_and_check(
            t_done + RECLAIM_COOLDOWN,
            spike_over,
            cfg,
            HardPressureLevel::LocalOverOsBudget,
            false,
        ),
        None,
        "low-yield local reclaim must back off beyond base 1 s RECLAIM_COOLDOWN"
    );
    let backoff_1 = reclaim_backoff_cooldown(1);
    let (wake_reason, wake_cfg) = tracker
        .observe_sample_and_check(
            t_done + backoff_1,
            spike_over,
            cfg,
            HardPressureLevel::LocalOverOsBudget,
            false,
        )
        .expect("observe_sample must wake reclaim once backed-off cooldown elapses");
    assert!(matches!(wake_reason, RefusalReason::Local { .. }));
    assert_eq!(wake_cfg, cfg);

    // 4. Dropping back under ceiling clears cooldown and backoff streak and returns None.
    let t_ok = t_done + backoff_1 + Duration::from_secs(1);
    let _ = tracker.finish_reclaim_sample(t_ok, spike_over, 1, cfg, wake_reason, Some(under_after));
    assert_eq!(tracker.zero_yield_streak(), 0);
    assert_eq!(
        tracker.observe_sample_and_check(t_ok, under_after, cfg, HardPressureLevel::None, false),
        None
    );

    // 5. Even with BudgetConfig::disabled(), hard OS over-budget pressure synthesizes an OS ceiling
    //    so post-reclaim finish_reclaim_sample properly enforces RECLAIM_COOLDOWN.
    let disabled = BudgetConfig::disabled();
    let (hard_reason, hard_cfg) = tracker
        .observe_sample_and_check(
            t_ok + Duration::from_secs(1),
            spike_over,
            disabled,
            HardPressureLevel::LocalOverOsBudget,
            false,
        )
        .expect("hard OS local over-budget must trigger reclaim wake even when UCL_LOCAL_BUDGET is unset");
    assert!(matches!(
        hard_reason,
        RefusalReason::Local { local_budget, .. } if local_budget == 5226 * MB
    ));
    assert_eq!(hard_cfg.local_bytes, Some(5226 * MB));
    let t_hard_done = t_ok + Duration::from_secs(2);
    let _ = tracker.finish_reclaim_sample(t_hard_done, spike_over, 1, hard_cfg, hard_reason, Some(spike_over));
    assert_eq!(
        tracker.observe_sample_and_check(
            t_hard_done + Duration::from_millis(500),
            spike_over,
            disabled,
            HardPressureLevel::LocalOverOsBudget,
            false,
        ),
        None,
        "hard-tier reclaim wake must also obey RECLAIM_COOLDOWN"
    );
}

#[test]
fn observe_vram_segments_refreshes_cache_and_wakes_reclaim_worker() {
    let Ok(dev) = crate::gpu::agility::create_device(
        None,
        windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
    ) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    let cfg = resolve_config_with_os_margin(Some("auto"), None, None);
    let initial_low = MemorySample {
        local_usage: 4606 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 2000 * MB,
        non_local_os_budget: 7395 * MB,
    };
    let after_reclaim = MemorySample {
        local_usage: 4800 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 2000 * MB,
        non_local_os_budget: 7395 * MB,
    };
    let seen_before_local = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let seen_clone = std::sync::Arc::clone(&seen_before_local);
    let _on = set_test_hard_reclaim_enabled(true);
    let _hook = set_test_residency_reclaim_hook(move |_, before, _| {
        seen_clone.store(before.local_usage, std::sync::atomic::Ordering::Release);
        Some(after_reclaim)
    });
    let _budget = set_test_residency_budget(cfg, Some(Box::new(move || Some(initial_low))));

    // Initial reservation seeds TRACKER.cached at 4606 MB and records `dev` in LAST_DEVICE.
    let res = unsafe { reserve_local_budget(&dev, 4 * MB) }.expect("4606 + 4 <= 5034");
    res.commit(4 * MB);

    // Sampler observes real VRAM climbing to 5407 MB > 5226 MB OS budget: must refresh cache and
    // wake ucl-local-reclaim asynchronously with the 5407 MB reading.
    let done_before = test_local_reclaim_finished_count();
    let hard_active = observe_vram_segments(
        Some(Segment { usage: 5407 * MB, budget: 5226 * MB }),
        Some(Segment { usage: 2000 * MB, budget: 7395 * MB }),
    );
    assert!(hard_active);
    wait_for_test_local_reclaim_finish(done_before, Duration::from_secs(5));
    assert_eq!(
        seen_before_local.load(std::sync::atomic::Ordering::Acquire),
        5407 * MB,
        "reclaim worker must receive the fresh 5407 MB observation from observe_vram_segments"
    );

    reset_global_local_budget_for_test();
}

#[test]
fn reclaim_backoff_cooldown_grows_exponentially_and_resets_on_yield_or_clear() {
    assert_eq!(RECLAIM_COOLDOWN, Duration::from_secs(1));
    assert_eq!(RECLAIM_COOLDOWN_MAX, Duration::from_secs(15));
    assert_eq!(RECLAIM_LOW_YIELD_BYTES, 8 * MB);
    assert_eq!(RECLAIM_GOOD_YIELD_BYTES, 16 * MB);

    assert_eq!(reclaim_backoff_cooldown(0), Duration::from_secs(1));
    assert_eq!(reclaim_backoff_cooldown(1), Duration::from_secs(2));
    assert_eq!(reclaim_backoff_cooldown(2), Duration::from_secs(4));
    assert_eq!(reclaim_backoff_cooldown(3), Duration::from_secs(8));
    assert_eq!(reclaim_backoff_cooldown(4), Duration::from_secs(15));
    assert_eq!(reclaim_backoff_cooldown(5), Duration::from_secs(15));
    assert_eq!(reclaim_backoff_cooldown(u32::MAX), Duration::from_secs(15));

    let mut tracker = LocalBudgetTracker::new();
    let budget = 7400 * MB;
    let cfg = BudgetConfig::local_only(budget);
    let heap = 16 * MB;
    let over = MemorySample::local_only(7450 * MB);
    let reason = RefusalReason::Local { local_usage: over.local_usage, local_budget: budget };

    let mut now = Instant::now();
    // Initial refusal requests reclaim immediately.
    assert!(matches!(
        tracker.check(now, heap, budget, || Some(over.local_usage)),
        CheckDecision::Refuse { request_reclaim: true, .. }
    ));

    // Five consecutive zero/low-yield (< 8 MiB) reclaims progress cooldown: 2s -> 4s -> 8s -> 15s -> 15s.
    for (idx, expected_cooldown) in [
        Duration::from_secs(2),
        Duration::from_secs(4),
        Duration::from_secs(8),
        Duration::from_secs(15),
        Duration::from_secs(15),
    ]
    .into_iter()
    .enumerate()
    {
        let freed_sim = if idx == 1 { 4 * MB } else { 0 };
        let after = MemorySample::local_only(over.local_usage - freed_sim);
        let _ = tracker.finish_reclaim_sample(now, over, heap, cfg, reason, Some(after));
        assert_eq!(tracker.zero_yield_streak(), (idx + 1) as u32);

        // 1 ms before the backed-off cooldown elapses: still suppressed.
        let t_early = now + expected_cooldown - Duration::from_millis(1);
        assert!(matches!(
            tracker.check(t_early, heap, budget, || Some(over.local_usage)),
            CheckDecision::Refuse { request_reclaim: false, .. }
        ));

        // Exactly at the backed-off cooldown: wakes reclaim again.
        now += expected_cooldown;
        assert!(matches!(
            tracker.check(now, heap, budget, || Some(over.local_usage)),
            CheckDecision::Refuse { request_reclaim: true, .. }
        ));
    }

    // Hysteresis band (8 MiB <= freed < 16 MiB): keeps streak unchanged (5).
    let _ = tracker.finish_reclaim_sample(
        now,
        over,
        heap,
        cfg,
        reason,
        Some(MemorySample::local_only(over.local_usage - 10 * MB)),
    );
    assert_eq!(tracker.zero_yield_streak(), 5);

    // Good yield (>= 16 MiB freed, even while still over ceiling) resets streak to 0 -> 1 s cooldown.
    now += Duration::from_secs(15);
    assert!(matches!(
        tracker.check(now, heap, budget, || Some(over.local_usage)),
        CheckDecision::Refuse { request_reclaim: true, .. }
    ));
    let _ = tracker.finish_reclaim_sample(
        now,
        over,
        heap,
        cfg,
        reason,
        Some(MemorySample::local_only(over.local_usage - 16 * MB)),
    );
    assert_eq!(tracker.zero_yield_streak(), 0);
    now += RECLAIM_COOLDOWN;
    assert!(matches!(
        tracker.check(now, heap, budget, || Some(over.local_usage)),
        CheckDecision::Refuse { request_reclaim: true, .. }
    ));

    // Advance streak to 2, then verify reported_local_freed >= 16 MiB resets streak even if DXGI delta == 0.
    let _ = tracker.finish_reclaim_sample(now, over, heap, cfg, reason, Some(over));
    now += Duration::from_secs(2);
    let _ = tracker.check(now, heap, budget, || Some(over.local_usage));
    let _ = tracker.finish_reclaim_sample(now, over, heap, cfg, reason, Some(over));
    assert_eq!(tracker.zero_yield_streak(), 2);
    now += Duration::from_secs(4);
    let _ = tracker.check(now, heap, budget, || Some(over.local_usage));
    let _ = tracker.finish_reclaim_sample_since_with_reported(
        now,
        over,
        heap,
        cfg,
        reason,
        Some(over),
        0,
        16 * MB,
    );
    assert_eq!(tracker.zero_yield_streak(), 0);

    // Advance streak again, then verify poll under ceiling resets streak to 0.
    now += RECLAIM_COOLDOWN;
    let _ = tracker.check(now, heap, budget, || Some(over.local_usage));
    let _ = tracker.finish_reclaim_sample(now, over, heap, cfg, reason, Some(over));
    assert_eq!(tracker.zero_yield_streak(), 1);
    tracker.note_poll_under_ceiling(MemorySample::local_only(7200 * MB), cfg);
    assert_eq!(tracker.zero_yield_streak(), 0);

    // Advance streak again, then verify TotalNearOsBudget / TotalResidency immediately resets streak.
    let _ = tracker.finish_reclaim_sample(now, over, heap, cfg, reason, Some(over));
    assert_eq!(tracker.zero_yield_streak(), 1);
    let full_sample = MemorySample {
        local_usage: 7450 * MB,
        local_os_budget: 7400 * MB,
        non_local_usage: 6500 * MB,
        non_local_os_budget: 7000 * MB,
    };
    now += RECLAIM_COOLDOWN;
    let res = tracker.observe_sample_and_check(
        now,
        full_sample,
        cfg,
        HardPressureLevel::Both,
        false,
    );
    assert!(res.is_some(), "hard_total pressure must reset local zero-yield backoff and wake at 1 s");
    assert_eq!(tracker.zero_yield_streak(), 0);

    // Direct OOM reset helper clears streak back to 0.
    let _ = tracker.finish_reclaim_sample(now, over, heap, cfg, reason, Some(over));
    assert_eq!(tracker.zero_yield_streak(), 1);
    tracker.reset_reclaim_backoff();
    assert_eq!(tracker.zero_yield_streak(), 0);
}

#[test]
fn update_hard_pressure_tracks_non_local_headroom_low_signal() {
    use crate::hle::d3d12x::vram::local_budget::{non_local_headroom_low, update_hard_pressure};

    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();
    let _en = set_test_hard_reclaim_enabled(true);
    let cfg = BudgetConfig::default();

    // Healthy non-local headroom (512 MiB exact): non_local_headroom_low stays false even when
    // local VRAM exceeds OS local.Budget.
    let healthy_nl = MemorySample {
        local_usage: 5400 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: (7395 - 512) * MB,
        non_local_os_budget: 7395 * MB,
    };
    let _ = update_hard_pressure(healthy_nl, cfg);
    assert!(!non_local_headroom_low());

    // Non-local headroom drops 1 byte below 512 MiB: non_local_headroom_low turns true.
    let tight_nl = MemorySample {
        non_local_usage: (7395 - 512) * MB + 1,
        ..healthy_nl
    };
    let _ = update_hard_pressure(tight_nl, cfg);
    assert!(non_local_headroom_low());

    // Recovering non-local headroom clears non_local_headroom_low back to false.
    let _ = update_hard_pressure(healthy_nl, cfg);
    assert!(!non_local_headroom_low());
    reset_global_local_budget_for_test();
}

#[test]
fn local_reason_with_total_over_ceiling_resets_backoff_and_enables_non_local_reclaim() {
    let cfg = BudgetConfig {
        local_bytes: Some(5000 * MB),
        local_os_margin_bytes: None,
        local_os_margin_auto: false,
        total_headroom_bytes: Some(512 * MB),
    };
    let heap = 16 * MB;
    // OS budgets: local 5000 MB + non-local 7700 MB = 12700 MB; total ceiling = 12188 MB.
    // Non-local headroom in `both_over` is 7700 - 7100 = 600 MB (>= 512 MB), so non-local
    // reclaim would not trigger from non-local headroom alone unless `!total_residency_fits` fires.
    let local_only = MemorySample {
        local_usage: 5100 * MB,
        local_os_budget: 5000 * MB,
        non_local_usage: 3000 * MB,
        non_local_os_budget: 7700 * MB,
    };
    let both_over = MemorySample {
        local_usage: 5100 * MB,
        local_os_budget: 5000 * MB,
        non_local_usage: 7100 * MB, // total = 12200 MB > 12188 MB ceiling
        non_local_os_budget: 7700 * MB,
    };
    let near_total = MemorySample {
        non_local_usage: 7080 * MB, // total = 12180 MB <= 12188 MB; + 16 MB = 12196 > 12188
        ..local_only
    };

    // Sanity-check that `check_ceilings` reports `Local` first even when total is also exceeded.
    assert!(total_residency_fits(local_only, 0, heap, cfg));
    assert!(!total_residency_fits(both_over, 0, heap, cfg));
    let local_reason = check_ceilings(both_over, heap, cfg).expect("both ceilings exceeded");
    assert!(
        matches!(local_reason, RefusalReason::Local { .. }),
        "local ceiling is checked before total ceiling"
    );

    // 1. Build a backed-off local-only zero-yield streak of 2 (cooldown = 4 s).
    let mut tracker = LocalBudgetTracker::new();
    let mut now = Instant::now();
    assert!(matches!(
        tracker.check_residency(now, heap, cfg, || Some(local_only)),
        CheckDecision::Refuse { reason: RefusalReason::Local { .. }, request_reclaim: true, .. }
    ));
    let _ = tracker.finish_reclaim_sample(now, local_only, heap, cfg, local_reason, Some(local_only));
    assert_eq!(tracker.zero_yield_streak(), 1);
    now += reclaim_backoff_cooldown(1);
    assert!(matches!(
        tracker.check_residency(now, heap, cfg, || Some(local_only)),
        CheckDecision::Refuse { reason: RefusalReason::Local { .. }, request_reclaim: true, .. }
    ));
    let _ = tracker.finish_reclaim_sample(now, local_only, heap, cfg, local_reason, Some(local_only));
    assert_eq!(tracker.zero_yield_streak(), 2);

    // 2. At +1 s (< 4 s local backoff), a fresh refusal where BOTH local and total exceed ceiling
    //    returns `RefusalReason::Local`, yet must reset `zero_yield_streak` to 0 and wake reclaim.
    now += RECLAIM_COOLDOWN;
    assert!(matches!(
        tracker.check_residency(now, heap, cfg, || Some(both_over)),
        CheckDecision::Refuse { reason: RefusalReason::Local { .. }, request_reclaim: true, .. }
    ));
    assert_eq!(tracker.zero_yield_streak(), 0);

    // 3. Reclaim scope for that `RefusalReason::Local` must include `non_local = true` whenever
    //    `!total_residency_fits` is true (including via `in_flight`), even with 600 MiB non-local
    //    headroom and ample host RAM, while pure local-only pressure stays local-only.
    let local_scope = reclaim_scope_for_sample(
        false,
        local_only,
        0,
        heap,
        cfg,
        local_reason,
        Some(2048 * MB),
        false,
    );
    assert_eq!(local_scope, ReclaimScope { local: true, non_local: false, host_ram: false });
    let both_scope = reclaim_scope_for_sample(
        false,
        both_over,
        0,
        heap,
        cfg,
        local_reason,
        Some(2048 * MB),
        false,
    );
    assert_eq!(both_scope, ReclaimScope { local: true, non_local: true, host_ram: false });
    assert!(both_scope.trims_non_local());
    let in_flight_scope = reclaim_scope_for_sample(
        false,
        near_total,
        heap,
        0,
        cfg,
        local_reason,
        Some(2048 * MB),
        false,
    );
    assert_eq!(in_flight_scope, ReclaimScope { local: true, non_local: true, host_ram: false });

    // 4. `finish_reclaim_sample` with 0 local freed while total is over must NOT grow
    //    `zero_yield_streak` (with a post-reclaim sample, with `None`, or when total crosses
    //    ceiling during reclaim).
    let _ = tracker.finish_reclaim_sample(now, both_over, heap, cfg, local_reason, Some(both_over));
    assert_eq!(tracker.zero_yield_streak(), 0);
    let _ = tracker.finish_reclaim_sample(now, both_over, heap, cfg, local_reason, None);
    assert_eq!(tracker.zero_yield_streak(), 0);
    let _ = tracker.finish_reclaim_sample(now, local_only, heap, cfg, local_reason, Some(local_only));
    assert_eq!(tracker.zero_yield_streak(), 1);
    let _ = tracker.finish_reclaim_sample(now, local_only, heap, cfg, local_reason, Some(both_over));
    assert_eq!(tracker.zero_yield_streak(), 0);

    // 5. `note_default_alloc_and_check` crossing total under `RefusalReason::Local` resets local
    //    zero-yield backoff and wakes at +1 s instead of waiting for 4 s local backoff.
    let _ = tracker.finish_reclaim_sample(now, local_only, heap, cfg, local_reason, Some(local_only));
    let _ = tracker.finish_reclaim_sample(now, local_only, heap, cfg, local_reason, Some(local_only));
    assert_eq!(tracker.zero_yield_streak(), 2);
    let _ = tracker.observe_sample_and_check(now, near_total, cfg, HardPressureLevel::None, true);
    assert_eq!(tracker.zero_yield_streak(), 2, "local-only near-total observation keeps streak");
    now += RECLAIM_COOLDOWN;
    let (_, note_reason) = tracker
        .note_default_alloc_and_check(now, heap, cfg, false)
        .expect("crossing total ceiling via note_default_alloc must clear local backoff and wake at 1 s");
    assert!(matches!(note_reason, RefusalReason::Local { .. }));
    assert_eq!(tracker.zero_yield_streak(), 0);

    // 6. Cached `probe_cached` hit within `CACHE_TTL` crossing total under `RefusalReason::Local`
    //    must also reset local zero-yield backoff and wake without a fresh DXGI query.
    let _ = tracker.finish_reclaim_sample(now, local_only, heap, cfg, local_reason, Some(local_only));
    let _ = tracker.finish_reclaim_sample(now, local_only, heap, cfg, local_reason, Some(local_only));
    assert_eq!(tracker.zero_yield_streak(), 2);
    now += RECLAIM_COOLDOWN;
    let _ = tracker.observe_sample_and_check(now, near_total, cfg, HardPressureLevel::None, true);
    assert_eq!(tracker.zero_yield_streak(), 2);
    now += Duration::from_millis(10);
    assert!(matches!(
        tracker.check_residency(now, heap, cfg, || panic!("cached sample within TTL must not query DXGI")),
        CheckDecision::Refuse { reason: RefusalReason::Local { .. }, request_reclaim: true, .. }
    ));
    assert_eq!(tracker.zero_yield_streak(), 0);

    // 7. `observe_sample_and_check` with `HardPressureLevel::None` (e.g. `UCL_HARD_VRAM_RECLAIM=0`)
    //    and `note_poll_under_ceiling` must also clear local zero-yield backoff when total is over.
    let _ = tracker.finish_reclaim_sample(now, local_only, heap, cfg, local_reason, Some(local_only));
    let _ = tracker.finish_reclaim_sample(now, local_only, heap, cfg, local_reason, Some(local_only));
    assert_eq!(tracker.zero_yield_streak(), 2);
    now += RECLAIM_COOLDOWN;
    let (obs_reason, _) = tracker
        .observe_sample_and_check(now, both_over, cfg, HardPressureLevel::None, false)
        .expect("observe_sample with total over ceiling must clear local backoff even when hard_level is None");
    assert!(matches!(obs_reason, RefusalReason::Local { .. }));
    assert_eq!(tracker.zero_yield_streak(), 0);

    let _ = tracker.finish_reclaim_sample(now, local_only, heap, cfg, local_reason, Some(local_only));
    assert_eq!(tracker.zero_yield_streak(), 1);
    tracker.note_poll_under_ceiling(both_over, cfg);
    assert_eq!(tracker.zero_yield_streak(), 0);
}

#[test]
fn observe_segments_runs_periodic_alloc_pool_trim_without_backoff_gating() {
    use crate::hle::d3d12x::vram::local_budget::{
        backoff_reset_epoch, observe_segments, reset_global_tracker_for_test,
        set_test_hard_reclaim_enabled, set_test_observe_alloc_trim_hook,
        set_test_residency_budget, test_global_lock,
    };
    use std::cell::RefCell;
    use std::rc::Rc;

    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_global_lock();
    reset_global_tracker_for_test();
    let cfg = BudgetConfig {
        local_bytes: None,
        local_os_margin_bytes: Some(192 * MB),
        local_os_margin_auto: false,
        total_headroom_bytes: Some(512 * MB),
    };
    let _budget = set_test_residency_budget(cfg, None);
    let _hard_on = set_test_hard_reclaim_enabled(true);

    let calls = Rc::new(RefCell::new(Vec::<bool>::new()));
    let calls_cb = Rc::clone(&calls);
    let _hook = set_test_observe_alloc_trim_hook(move |hard| calls_cb.borrow_mut().push(hard));

    // 1. Healthy local & non-local usage (< 5034 MB local ceiling): calls routine trim (`hard = false`).
    let _ = observe_segments(
        Some(Segment { usage: 4500 * MB, budget: 5226 * MB }),
        Some(Segment { usage: 3000 * MB, budget: 7395 * MB }),
    );
    // 2. Over effective local ceiling (`5100 > 5226 - 192 = 5034 MB`) but still <= OS budget:
    //    escalates allocator trim to `hard = true` immediately.
    let _ = observe_segments(
        Some(Segment { usage: 5100 * MB, budget: 5226 * MB }),
        Some(Segment { usage: 3000 * MB, budget: 7395 * MB }),
    );
    // 3. Repeated ticks while over OS budget (`5285 > 5226 MB`) STILL run allocator trim every tick
    //    (not suppressed by `reclaim_backoff` or `os_trim_backoff`).
    let _ = observe_segments(
        Some(Segment { usage: 5285 * MB, budget: 5226 * MB }),
        Some(Segment { usage: 4806 * MB, budget: 7395 * MB }),
    );
    let _ = observe_segments(
        Some(Segment { usage: 5285 * MB, budget: 5226 * MB }),
        Some(Segment { usage: 4806 * MB, budget: 7395 * MB }),
    );
    assert_eq!(
        *calls.borrow(),
        vec![false, true, true, true],
        "observe_segments must invoke alloc_pool trim on every tick with hard=(hard_active || local_over_budget)"
    );

    // 4. Recovery back below ceiling bumps `backoff_reset_epoch` and returns to `hard = false`.
    let epoch_before = backoff_reset_epoch();
    let _ = observe_segments(
        Some(Segment { usage: 4600 * MB, budget: 5226 * MB }),
        Some(Segment { usage: 3000 * MB, budget: 7395 * MB }),
    );
    assert!(
        backoff_reset_epoch() > epoch_before,
        "dropping back under ceilings must bump lock-free backoff_reset_epoch"
    );
    assert_eq!(*calls.borrow(), vec![false, true, true, true, false]);

    reset_global_tracker_for_test();
}

#[test]
fn tight_vram_margins_host_phys_floor_and_observe_host_staging_drain() {
    use crate::hle::d3d12x::vram::local_budget::{
        HOST_PHYS_LOW_BYTES, TIGHT_LOCAL_OS_MARGIN_BYTES, TIGHT_LOCAL_PRESSURE_MARGIN_BYTES,
        TIGHT_SOFT_L0_MARGIN_BYTES, host_phys_low, local_pressure_margin_bytes_for,
        observe_segments, parse_soft_l0_margin_for, reset_global_tracker_for_test,
        set_test_host_memory_avail, set_test_observe_host_staging_drain_hook,
        set_test_residency_budget, test_global_lock,
    };
    use std::cell::Cell;
    use std::rc::Rc;

    const MB: u64 = 1 << 20;
    assert_eq!(HOST_PHYS_LOW_BYTES, 256 * MB);
    assert_eq!(TIGHT_LOCAL_OS_MARGIN_BYTES, 256 * MB);
    assert_eq!(TIGHT_LOCAL_PRESSURE_MARGIN_BYTES, 384 * MB);
    assert_eq!(TIGHT_SOFT_L0_MARGIN_BYTES, 256 * MB);

    // Tight-VRAM (<= 6 GiB) vs > 6 GiB soft L0 & pressure margins, with explicit env override winning.
    assert_eq!(local_pressure_margin_bytes_for(5226 * MB), 384 * MB);
    assert_eq!(local_pressure_margin_bytes_for(6144 * MB), 384 * MB);
    assert_eq!(local_pressure_margin_bytes_for(8192 * MB), 256 * MB);
    assert_eq!(parse_soft_l0_margin_for(None, 5226 * MB), Some(256 * MB));
    assert_eq!(parse_soft_l0_margin_for(None, 8192 * MB), Some(192 * MB));
    assert_eq!(parse_soft_l0_margin_for(Some("128"), 5226 * MB), Some(128 * MB));
    assert_eq!(parse_soft_l0_margin_for(Some("0"), 5226 * MB), None);

    // Explicit UCL_LOCAL_OS_MARGIN_MB overrides tight-VRAM auto ceiling on 5226 MB.
    let auto_cfg = resolve_config_with_os_margin(Some("auto"), None, None);
    let explicit_cfg = resolve_config_with_os_margin(Some("auto"), None, Some("192"));
    let s5226 = MemorySample {
        local_usage: 4500 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 2000 * MB,
        non_local_os_budget: 7395 * MB,
    };
    assert_eq!(effective_local_ceiling(s5226, auto_cfg), Some(4970 * MB));
    assert_eq!(effective_local_ceiling(s5226, explicit_cfg), Some(5034 * MB));

    // Host physical RAM threshold (256 MiB) triggers staging trim/drain in observe_segments when below.
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_global_lock();
    reset_global_tracker_for_test();
    let _budget = set_test_residency_budget(auto_cfg, None);
    let drains = Rc::new(Cell::new(0u32));
    let drains_cb = Rc::clone(&drains);
    let _drain_hook = set_test_observe_host_staging_drain_hook(move || drains_cb.set(drains_cb.get() + 1));

    {
        let _ok = set_test_host_memory_avail(Some(HostMemoryAvail {
            avail_phys: 256 * MB,
            avail_commit: 8192 * MB,
        }));
        assert!(!host_phys_low());
        let _ = observe_segments(
            Some(Segment { usage: 4000 * MB, budget: 5226 * MB }),
            Some(Segment { usage: 2000 * MB, budget: 7395 * MB }),
        );
        assert_eq!(drains.get(), 0, "avail_phys == 256 MiB must not trigger low-phys staging drain");
    }
    {
        let _low = set_test_host_memory_avail(Some(HostMemoryAvail {
            avail_phys: 255 * MB,
            avail_commit: 8192 * MB,
        }));
        assert!(host_phys_low());
        let _ = observe_segments(
            Some(Segment { usage: 4000 * MB, budget: 5226 * MB }),
            Some(Segment { usage: 2000 * MB, budget: 7395 * MB }),
        );
        assert_eq!(drains.get(), 1, "avail_phys < 256 MiB must trigger host staging drain");
    }
    reset_global_tracker_for_test();
}

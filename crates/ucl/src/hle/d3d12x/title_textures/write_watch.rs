//! Reading and resetting the write watch, and what is measured of it.
use super::*;

mod reset_trace;
pub(super) mod claim_trace;

/// `refresh` before the title's ExecuteCommandLists of `lists` (its own pointers), registering
/// `tracked_writes` for page-view remap protection before `sparse::before_execute` releases `STATE`
/// and scanning any cooled `HOT_BLOCK`s overlapped by `tracked_reads` on submit.
pub(in crate::hle::d3d12x) unsafe fn refresh_for_with_writes(
    queue: *mut c_void,
    lists: &[*mut c_void],
    tracked_writes: &[(usize, usize)],
    tracked_reads: &[(usize, usize)],
) -> (super::super::sparse::PreparationOutcome, Option<super::super::sparse::TrackedWriteGuard>) {
    if BUSY.with(|b| b.get()) {
        return (super::super::sparse::PreparationOutcome::Ready, None);
    }
    let measure = super::super::memory_report::enabled();
    let t0 = std::time::Instant::now();
    let _refresh = REFRESH.lock().unwrap();
    let locked = std::time::Instant::now();
    super::super::submit_cost::lock_wait(locked.duration_since(t0));
    // with the lock: the look before this one is done, and its uploads are submitted
    let old = closed_before_last_look(lists);
    static N: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    let n = N[0].fetch_add(1, Ordering::Relaxed) + 1;
    let k = N[1].fetch_add(old as u64, Ordering::Relaxed) + old as u64;
    if n % 1024 == 0 {
        crate::xlog_info!(
            "D3D12.X: {k} of {n} ExecuteCommandLists so far had all their lists closed before the last look for CPU writes began ({})",
            if look_skip() { "their looks were left out" } else { "UCL_LOOK_SKIP=1 leaves their looks out" }
        );
    }
    let t1 = std::time::Instant::now();
    // (UCL's copy of the frame to its window reads no memory of the title)
    let presenting = super::super::present::presenting();
    let mut look = should_look(old, look_skip(), presenting);
    if !look && !presenting && !tracked_reads.is_empty() && hot_looks() && any_consumer_read_cold(tracked_reads) {
        look = true;
    }
    if look && super::super::write_watch_stats::on() {
        CLOSED_AGO.with(|c| c.set(youngest_closed(lists).map(|t| now_us().saturating_sub(t))));
    }
    let mut sample = measure.then(super::super::sparse::LookSample::default);
    let (outcome, tracked_guard) = own_work(|| refresh_once(queue, look, sample.as_mut(), tracked_writes, tracked_reads));
    super::super::submit_cost::refresh(t1.elapsed());
    if let Some(sample) = sample {
        super::super::sparse::note_look_sample(sample, locked.elapsed(), locked.duration_since(t0));
    }
    (outcome, tracked_guard)
}

/// Reusable `GetWriteWatch` output buffer length (65536 pointers = 512 KiB, covering up to
/// 256 MiB of 100%-dirty 4 KiB pages in a single kernel call instead of looping).
pub(super) const WATCH_BUF_LEN: usize = 65536;

/// The pages of `[base, base + size)` written since the last look, added to `dirty` and reset
/// (`page`: their size). A full `buf` goes on after the last page it reported: starting again at
/// `base` walked the pages already reset each time (4 GiB with every page written: 105 ms a
/// look, 47 ms going on).
#[derive(Default)]
pub(super) struct WatchMeasurement {
    pub(super) calls: u64,
    pub(super) elapsed_ns: u64,
    pub(super) pooled: u64,
    pub(super) helpers: u64,
}

pub(super) fn split_reset_write_watch_for(env: Option<&str>, under_wine: bool) -> bool {
    match env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        Some(_) => true,
        None => under_wine,
    }
}

/// Under Wine, `NtGetWriteWatch(WRITE_WATCH_FLAG_RESET, base, size, ...)` always runs
/// `set_page_vprot_bits` + `mprotect_range` across the entire queried range even when zero or a
/// handful of pages are dirty, turning multi-GiB write-watch looks into 9-18 ms `virtual_mutex`
/// stalls. Querying with flags `0` and calling `ResetWriteWatch` only on contiguous runs of
/// reported dirty pages avoids touching clean pages while keeping tracking lossless because UCL
/// copies/uploads reported pages strictly after `ResetWriteWatch` re-arms them.
fn split_reset_write_watch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        split_reset_write_watch_for(
            std::env::var("UCL_WINE_SPLIT_RESET_WATCH").ok().as_deref(),
            crate::util::under_wine(),
        )
    })
}

/// Visit minimal contiguous `(start, bytes)` runs of reported dirty pages without allocating.
pub(super) fn for_each_coalesced_page_run(
    pages: &[*mut c_void],
    page_bytes: usize,
    mut visit: impl FnMut(usize, usize),
) {
    if pages.is_empty() || page_bytes == 0 {
        return;
    }
    let mut cur: Option<(usize, usize)> = None;
    for &p in pages {
        let addr = p as usize;
        match cur {
            Some((start, len)) if start.saturating_add(len) == addr => {
                cur = Some((start, len.saturating_add(page_bytes)));
            }
            Some((start, len)) if addr >= start && addr < start.saturating_add(len) => {}
            Some((start, len)) => {
                visit(start, len);
                cur = Some((addr, page_bytes));
            }
            None => cur = Some((addr, page_bytes)),
        }
    }
    if let Some((start, len)) = cur {
        visit(start, len);
    }
}

/// Reset coalesced dirty page runs via `reset_fn(addr, bytes) -> ok`. If a multi-page run fails,
/// retry each page individually so sibling valid pages are still re-armed without dropping them.
/// Returns `(failed_pages, rescued_sibling_pages)`.
pub(super) fn reset_dirty_runs_with<F>(pages: &[*mut c_void], page_bytes: usize, mut reset_fn: F) -> (u64, u64)
where
    F: FnMut(usize, usize) -> bool,
{
    if pages.is_empty() || page_bytes == 0 {
        return (0, 0);
    }
    let mut failed = 0u64;
    let mut rescued = 0u64;
    for_each_coalesced_page_run(pages, page_bytes, |run_start, run_len| {
        if reset_fn(run_start, run_len) {
            return;
        }
        if run_len > page_bytes {
            let run_end = run_start.saturating_add(run_len);
            let mut p = run_start;
            while p < run_end {
                let step = page_bytes.min(run_end - p);
                if reset_fn(p, step) {
                    rescued += 1;
                } else {
                    failed += 1;
                }
                let Some(next) = p.checked_add(step) else { break };
                p = next;
            }
        } else {
            failed += 1;
        }
    });
    (failed, rescued)
}

/// Coalesce reported dirty page addresses into minimal contiguous `(start, bytes)` runs for
/// `ResetWriteWatch`.
#[cfg(test)]
pub(super) fn coalesce_page_runs(pages: &[*mut c_void], page_bytes: usize) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    for_each_coalesced_page_run(pages, page_bytes, |start, len| runs.push((start, len)));
    runs
}

// The returned page list can never exceed the number of intersected
// 4 KiB pages (including both partial endpoints). Keep the scratch buffer
// and its large-range pagination, but avoid asking the OS for 512 KiB of
// output for a one-block query. Use the same guest page floor as the reset.
pub(super) fn watch_page_limit(at: usize, end: usize, capacity: usize) -> usize {
    if at >= end { return 0; }
    capacity.min(((end - 1) >> 12) - (at >> 12) + 1)
}

/// Parse `UCL_WATCH_BOUND_PAGES`: default ON (`true`) so `GetWriteWatch` bounds its output array
/// to `min(buf.len(), pages_in_span)` instead of probing/locking 128 output pages on every small
/// span; explicit `=0`, `=false`, or `=off` opts out.
fn bound_watch_pages_for(env: Option<&str>) -> bool {
    !env.map(str::trim).is_some_and(|v| {
        v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off")
    })
}

pub(super) fn bound_watch_pages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| bound_watch_pages_for(std::env::var("UCL_WATCH_BOUND_PAGES").ok().as_deref()))
}

#[test]
fn bound_watch_pages_defaults_on_and_allows_explicit_opt_out() {
    assert!(bound_watch_pages_for(None));
    assert!(bound_watch_pages_for(Some("")));
    assert!(bound_watch_pages_for(Some("1")));
    assert!(bound_watch_pages_for(Some("true")));
    assert!(bound_watch_pages_for(Some("on")));
    assert!(!bound_watch_pages_for(Some("0")));
    assert!(!bound_watch_pages_for(Some(" 0 ")));
    assert!(!bound_watch_pages_for(Some("false")));
    assert!(!bound_watch_pages_for(Some("FALSE")));
    assert!(!bound_watch_pages_for(Some("off")));
    assert!(!bound_watch_pages_for(Some(" Off ")));
}

#[test]
fn watch_page_capacity_covers_partial_endpoints_and_paginates() {
    assert_eq!(watch_page_limit(0, 0, WATCH_BUF_LEN), 0);
    assert_eq!(watch_page_limit(0x1000, 0x2000, WATCH_BUF_LEN), 1);
    assert_eq!(watch_page_limit(0x1fff, 0x2001, WATCH_BUF_LEN), 2);
    assert_eq!(watch_page_limit(0, 256 << 10, WATCH_BUF_LEN), 64);
    assert_eq!(watch_page_limit(0, (256 << 20) + 1, WATCH_BUF_LEN), WATCH_BUF_LEN);
    assert_eq!(watch_page_limit(usize::MAX - 4096, usize::MAX, WATCH_BUF_LEN), 2);
    assert_eq!(watch_page_limit(0, usize::MAX, 2), 2);
    assert_eq!(watch_page_limit(0, usize::MAX, 0), 0);
}

pub(super) unsafe fn take_written_with_options(
    base: usize,
    size: usize,
    buf: &mut [*mut c_void],
    dirty: &mut Vec<usize>,
    page: &mut u32,
    mut measurement: Option<&mut WatchMeasurement>,
    split_reset: bool,
    mut deep_log: Option<&mut Vec<(std::time::Duration, usize, usize)>>,
) -> bool {
    let Some(end) = base.checked_add(size) else { return false };
    let mut at = base;
    // (`UCL_LOOK_STATS=2`: each call timed, for the look split)
    let split = super::super::write_watch_stats::deep();
    let watch_flags = if split_reset { 0 } else { WRITE_WATCH_FLAG_RESET };
    let bounded = bound_watch_pages();
    let trace_reset = split_reset && reset_trace::enabled();
    while at < end {
        let capacity = if bounded { watch_page_limit(at, end, buf.len()) } else { buf.len() };
        if capacity == 0 { return false; }
        let mut n = capacity;
        let t = (split || measurement.is_some() || trace_reset).then(std::time::Instant::now);
        let failed = GetWriteWatch(watch_flags, at as *const c_void, end - at, buf.as_mut_ptr(), &mut n, page) != 0;
        let queried = trace_reset.then(std::time::Instant::now);
        let mut reset_failed = 0u64;
        if !failed && split_reset && n > 0 {
            let page_bytes = (*page as usize).max(0x1000);
            let (failed_pages, rescued_pages) = reset_dirty_runs_with(&buf[..n], page_bytes, |at, len| {
                ResetWriteWatch(at as *const c_void, len) == 0
            });
            reset_failed = failed_pages;
            if failed_pages > 0 {
                static RESET_FAIL_EVENTS: AtomicU64 = AtomicU64::new(0);
                let ev = RESET_FAIL_EVENTS.fetch_add(1, Ordering::Relaxed).saturating_add(1);
                if ev.is_power_of_two() {
                    crate::xlog_warn!(
                        "D3D12.X: ResetWriteWatch failed on {} page(s) (rescued {} sibling page(s) via per-page fallback; event #{}; failed pages remain dirty in OS if still mapped)",
                        failed_pages,
                        rescued_pages,
                        ev,
                    );
                }
            }
        }
        if let Some(t) = t {
            let took = t.elapsed();
            if let Some(queried) = queried {
                reset_trace::record(
                    end - at, if failed { &[] } else { &buf[..n] }, *page, failed,
                    reset_failed, queried.saturating_duration_since(t), took,
                );
            }
            if split {
                let pages = if failed { 0 } else { n };
                if let Some(log) = deep_log.as_deref_mut() {
                    log.push((took, end - at, pages));
                } else {
                    super::super::write_watch_stats::watch_call(took, end - at, pages);
                }
            }
            if let Some(m) = measurement.as_mut() {
                m.calls += 1;
                m.elapsed_ns = m.elapsed_ns.saturating_add(took.as_nanos().min(u64::MAX as u128) as u64);
            }
        }
        if failed {
            return false;
        }
        let before_len = dirty.len();
        dirty.extend(buf[..n].iter().map(|&p| p as usize));
        if n > 0 && crate::ram_telemetry::idle_dup::is_active() {
            crate::ram_telemetry::idle_dup::note_cpu_write_pages(&dirty[before_len..]);
        }
        if n == 0 || n < capacity {
            break;
        }
        let Some(next) = (buf[n - 1] as usize).checked_add(*page as usize) else { return false };
        at = next;
    }
    true
}

#[cfg(test)]
pub(super) unsafe fn take_written_with_reset_mode(
    base: usize,
    size: usize,
    buf: &mut [*mut c_void],
    dirty: &mut Vec<usize>,
    page: &mut u32,
    measurement: Option<&mut WatchMeasurement>,
    split_reset: bool,
) -> bool {
    take_written_with_options(base, size, buf, dirty, page, measurement, split_reset, None)
}

#[cfg(test)]
pub(super) unsafe fn take_written(
    base: usize,
    size: usize,
    buf: &mut [*mut c_void],
    dirty: &mut Vec<usize>,
    page: &mut u32,
    measurement: Option<&mut WatchMeasurement>,
) -> bool {
    take_written_with_reset_mode(base, size, buf, dirty, page, measurement, split_reset_write_watch())
}

/// Scan a (possibly coalesced) hot run `(base, size)` via `scan_span`. If the coalesced call
/// fails (`false`), fall back to scanning every overlapping clipped sub-range from the original
/// watched `ranges` individually so a single failing bridged gap can never drop dirty pages on
/// either side (preserving any pages already collected before failure). Skips redundant retry when
/// the failed span was already a single un-bridged exact entry of `ranges`.
pub(super) fn scan_coalesced_or_fallback(
    base: usize,
    size: usize,
    ranges: &[(usize, usize)],
    mut scan_span: impl FnMut(usize, usize) -> bool,
) -> bool {
    if scan_span(base, size) {
        return true;
    }
    let Some(end) = base.checked_add(size) else { return false };
    let mut slices: Vec<(usize, usize)> = Vec::new();
    for &(r_base, r_size) in ranges {
        if r_size == 0 {
            continue;
        }
        let r_end = r_base.saturating_add(r_size);
        if r_end <= base || r_base >= end {
            continue;
        }
        let lo = base.max(r_base);
        let hi = end.min(r_end);
        if lo < hi {
            slices.push((lo, hi - lo));
        }
    }
    if slices.is_empty() || (slices.len() == 1 && slices[0] == (base, size)) {
        return false;
    }
    let mut all_ok = true;
    for (lo, len) in slices {
        if !scan_span(lo, len) {
            all_ok = false;
        }
    }
    all_ok
}

/// Take written pages for a hot run `(base, size)` that may bridge intra-allocation `WATCH_GAP`
/// cold gaps, falling back to the underlying individual `ranges` slices if `GetWriteWatch` fails
/// on the bridged span. When `deep_log` is `Some`, `UCL_LOOK_STATS=2` records are appended there
/// instead of touching thread-local stats on a worker thread.
pub(super) unsafe fn take_written_with_fallback_recorded(
    base: usize,
    size: usize,
    ranges: &[(usize, usize)],
    buf: &mut [*mut c_void],
    dirty: &mut Vec<usize>,
    page: &mut u32,
    mut measurement: Option<&mut WatchMeasurement>,
    mut deep_log: Option<&mut Vec<(std::time::Duration, usize, usize)>>,
) -> bool {
    let split_reset = split_reset_write_watch();
    scan_coalesced_or_fallback(base, size, ranges, |lo, len| unsafe {
        take_written_with_options(
            lo,
            len,
            buf,
            dirty,
            page,
            measurement.as_deref_mut(),
            split_reset,
            deep_log.as_deref_mut(),
        )
    })
}

/// Take written pages for a hot run `(base, size)` that may bridge intra-allocation `WATCH_GAP`
/// cold gaps, falling back to the underlying individual `ranges` slices if `GetWriteWatch` fails
/// on the bridged span.
pub(super) unsafe fn take_written_with_fallback(
    base: usize,
    size: usize,
    ranges: &[(usize, usize)],
    buf: &mut [*mut c_void],
    dirty: &mut Vec<usize>,
    page: &mut u32,
    measurement: Option<&mut WatchMeasurement>,
) -> bool {
    take_written_with_fallback_recorded(base, size, ranges, buf, dirty, page, measurement, None)
}

static WATCH_TRACE_TOTALS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Whether the upcoming `note_watch_measurement` call lands on its power-of-two diagnostic log
/// tick (looks 1, 2, 4, 8, ...), used to avoid cloning `wanted` and running `plan_watch_ranges`
/// on every hot `watch_cache` miss when `UCL_ACTIVITY=1`.
pub(super) fn next_watch_trace_logs() -> bool {
    WATCH_TRACE_TOTALS[0].load(Ordering::Relaxed).saturating_add(1).is_power_of_two()
}

pub(super) fn note_watch_measurement(ranges: &[(usize, usize)], measurement: &WatchMeasurement) {
    let (wanted_bytes, excess_bytes, tex_bytes, sparse_bytes, mirror_bytes, mirror_all_bytes) = *WATCH_PLAN.lock().unwrap();
    let values = [
        1,
        wanted_bytes as u64,
        excess_bytes as u64,
        ranges.len() as u64,
        measurement.calls,
        measurement.elapsed_ns,
    ];
    let mut totals = [0u64; 6];
    for (i, value) in values.into_iter().enumerate() {
        totals[i] = WATCH_TRACE_TOTALS[i].fetch_add(value, Ordering::Relaxed).saturating_add(value);
    }
    if totals[0].is_power_of_two() {
        crate::xlog_info!(
            "write-watch trace: {} looks, {} MB wanted + {} MB gaps (last: tex={} MB, sparse={} MB, mirrors={} MB / {} MB all), {} planned / {} actual calls, {} us in GetWriteWatch",
            totals[0], totals[1] >> 20, totals[2] >> 20, tex_bytes >> 20, sparse_bytes >> 20, mirror_bytes >> 20, mirror_all_bytes >> 20, totals[3], totals[4], totals[5] / 1000
        );
    }
}

#[cfg(test)]
mod coalesce_page_run_tests {
    #![cfg(feature = "t-d3d12x-sparse")]
    use super::*;

    #[test]
    fn for_each_coalesced_page_run_matches_minimal_contiguous_runs_without_losing_pages() {
        let p = |addr: usize| addr as *mut c_void;
        let mut empty = Vec::new();
        for_each_coalesced_page_run(&[], 0x1000, |a, n| empty.push((a, n)));
        assert!(empty.is_empty());

        let mut zero_page = Vec::new();
        for_each_coalesced_page_run(&[p(0x10000)], 0, |a, n| zero_page.push((a, n)));
        assert!(zero_page.is_empty());

        let pages = [
            p(0x20000),
            p(0x20000), // duplicate
            p(0x21000),
            p(0x22000),
            p(0x21000), // inside current run
            p(0x25000), // gap
            p(0x26000),
        ];
        assert_eq!(coalesce_page_runs(&pages, 0x1000), vec![(0x20000, 0x3000), (0x25000, 0x2000)]);
    }

    #[test]
    fn reset_dirty_runs_falls_back_per_page_and_rescues_siblings() {
        let p = |addr: usize| addr as *mut c_void;
        let pages = [p(0x20000), p(0x21000), p(0x22000), p(0x30000)];

        // (a) Happy path: single call per coalesced run.
        let mut ok_calls = Vec::new();
        let (failed, rescued) = reset_dirty_runs_with(&pages, 0x1000, |at, len| {
            ok_calls.push((at, len));
            true
        });
        assert_eq!((failed, rescued), (0, 0));
        assert_eq!(ok_calls, vec![(0x20000, 0x3000), (0x30000, 0x1000)]);

        // (b) Bad middle page in coalesced run: siblings rescued via per-page fallback.
        let mut calls = Vec::new();
        let (failed, rescued) = reset_dirty_runs_with(&pages, 0x1000, |at, len| {
            calls.push((at, len));
            let end = at + len;
            !(at <= 0x21000 && 0x21000 < end)
        });
        assert_eq!((failed, rescued), (1, 2));
        assert_eq!(
            calls,
            vec![
                (0x20000, 0x3000),
                (0x20000, 0x1000),
                (0x21000, 0x1000),
                (0x22000, 0x1000),
                (0x30000, 0x1000),
            ]
        );

        // (c) Single-page failure must NOT double-call the same page.
        let mut single_calls = Vec::new();
        let (failed, rescued) = reset_dirty_runs_with(&[p(0x40000)], 0x1000, |at, len| {
            single_calls.push((at, len));
            false
        });
        assert_eq!((failed, rescued), (1, 0));
        assert_eq!(single_calls, vec![(0x40000, 0x1000)]);
    }

    #[test]
    fn coalesced_span_failure_falls_back_to_individual_subranges_capturing_both_sides() {
        let m = 1usize << 20;
        // Two watched ranges separated by a 12 MiB gap, coalesced into a 16 MiB bridged hot run.
        let ranges = [(1000 * m, 2 * m), (1014 * m, 2 * m), (1100 * m, 2 * m)];
        let bridged = (1000 * m, 16 * m);

        let mut calls = Vec::new();
        let mut dirty = Vec::new();
        let ok = scan_coalesced_or_fallback(bridged.0, bridged.1, &ranges, |lo, len| {
            calls.push((lo, len));
            if (lo, len) == bridged {
                // Simulate a partial pre-failure page already collected, then GetWriteWatch error.
                dirty.push(1000 * m);
                false
            } else if (lo, len) == (1000 * m, 2 * m) {
                dirty.push(1000 * m + 0x1000);
                true
            } else if (lo, len) == (1014 * m, 2 * m) {
                dirty.push(1014 * m + 0x2000);
                true
            } else {
                false
            }
        });
        assert!(ok);
        assert_eq!(calls, vec![bridged, (1000 * m, 2 * m), (1014 * m, 2 * m)]);
        // Both sides of the bridged gap AND the pre-failure page must be preserved.
        assert_eq!(dirty, vec![1000 * m, 1000 * m + 0x1000, 1014 * m + 0x2000]);

        // An un-bridged exact single range failure must NOT wastefully retry itself.
        let mut exact_calls = 0usize;
        let ok_exact = scan_coalesced_or_fallback(1000 * m, 2 * m, &ranges, |_, _| {
            exact_calls += 1;
            false
        });
        assert!(!ok_exact);
        assert_eq!(exact_calls, 1);
    }

    #[test]
    fn split_reset_write_watch_defaults_to_atomic_reset_on_windows() {
        // Native Windows (`under_wine == false`) must default to atomic `WRITE_WATCH_FLAG_RESET`
        // (false = no separate `ResetWriteWatch` syscalls); Wine defaults to split reset (true).
        assert!(!split_reset_write_watch_for(None, false));
        assert!(split_reset_write_watch_for(None, true));
        assert!(!split_reset_write_watch_for(Some("0"), true));
        assert!(!split_reset_write_watch_for(Some("false"), true));
        assert!(split_reset_write_watch_for(Some("1"), false));
    }

    /// Live Windows `VirtualAlloc(MEM_RESERVE | MEM_WRITE_WATCH)` test proving:
    /// 1. Intra-allocation coalescing across an uncommitted hole between two committed regions
    ///    succeeds in **1 `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` syscall**, returns dirty pages
    ///    from BOTH committed regions, and atomically resets them.
    /// 2. Coalescing NEVER bridges across two distinct `MEM_WRITE_WATCH` allocations.
    /// 3. `take_written_with_fallback` (`scan_coalesced_or_fallback`) recovers all dirty pages
    ///    from both committed regions if given an invalid bridged span (e.g. crossing into an
    ///    unwatched or distinct allocation).
    #[test]
    fn live_windows_coalesced_write_watch_bridges_uncommitted_gap_in_one_syscall_and_falls_back_safely() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const MB: usize = 1 << 20;
        const PAGE: usize = 0x1000;

        unsafe {
            // Reserve 64 MiB with MEM_WRITE_WATCH; commit ONLY [0, 2M) and [32M, 34M), leaving a
            // 30 MiB UNCOMMITTED hole inside the single OS reservation.
            let alloc_a = VirtualAlloc(
                std::ptr::null(),
                64 * MB,
                MEM_RESERVE | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as usize;
            assert_ne!(alloc_a, 0, "VirtualAlloc(MEM_RESERVE | MEM_WRITE_WATCH) failed");
            let c0 = alloc_a;
            let c1 = alloc_a + 32 * MB;
            assert_eq!(
                VirtualAlloc(c0 as *const c_void, 2 * MB, MEM_COMMIT, PAGE_READWRITE) as usize,
                c0
            );
            assert_eq!(
                VirtualAlloc(c1 as *const c_void, 2 * MB, MEM_COMMIT, PAGE_READWRITE) as usize,
                c1
            );

            // Second distinct MEM_WRITE_WATCH reservation to verify allocation-boundary safety.
            let alloc_b = VirtualAlloc(
                std::ptr::null(),
                4 * MB,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as usize;
            assert_ne!(alloc_b, 0);

            let allocs = [(alloc_a, 64 * MB), (alloc_b, 4 * MB)];
            let sub_ranges = [(c0, 2 * MB), (c1, 2 * MB), (alloc_b, 2 * MB)];

            // Coalesce with 256 MiB gap: c0 and c1 inside alloc_a collapse into ONE 34 MiB span
            // bridging the 30 MiB uncommitted hole, while alloc_b stays strictly separate.
            let coalesced = coalesce_ranges_in_allocs(&sub_ranges, &allocs, 256 * MB);
            assert_eq!(coalesced.len(), 2, "expected 1 span for alloc_a + 1 for alloc_b: {coalesced:x?}");
            let span_a = coalesced
                .iter()
                .copied()
                .find(|&(b, _)| b == c0)
                .expect("coalesced span for alloc_a");
            assert_eq!(span_a, (c0, 34 * MB));
            assert!(coalesced.contains(&(alloc_b, 2 * MB)));

            // Even with `usize::MAX` gap, two distinct OS allocations MUST NEVER be bridged.
            let coalesced_max = coalesce_ranges_in_allocs(&sub_ranges, &allocs, usize::MAX);
            assert_eq!(coalesced_max.len(), 2);

            let mut buf = vec![std::ptr::null_mut::<c_void>(); 1024];
            let (mut dirty, mut page) = (Vec::new(), PAGE as u32);
            // Clear any initial dirty state on both allocations.
            assert!(take_written_with_reset_mode(span_a.0, span_a.1, &mut buf, &mut dirty, &mut page, None, false));
            assert!(take_written_with_reset_mode(alloc_b, 2 * MB, &mut buf, &mut dirty, &mut page, None, false));
            dirty.clear();

            // Write 2 pages in c0 and 2 pages in c1 (across the 30 MiB uncommitted gap).
            let expected = vec![c0 + PAGE, c0 + 3 * PAGE, c1 + 2 * PAGE, c1 + 5 * PAGE];
            for &p in &expected {
                (p as *mut u8).write_volatile(0x5A);
            }

            // ONE coalesced `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` syscall captures all 4 pages
            // across the uncommitted gap and resets them atomically!
            let mut m = WatchMeasurement::default();
            let ok = take_written_with_fallback(
                span_a.0,
                span_a.1,
                &sub_ranges,
                &mut buf,
                &mut dirty,
                &mut page,
                Some(&mut m),
            );
            assert!(ok, "coalesced GetWriteWatch across uncommitted hole must succeed");
            assert_eq!(m.calls, 1, "expected exactly 1 GetWriteWatch syscall for bridged intra-alloc span");
            dirty.sort_unstable();
            assert_eq!(dirty, expected, "dirty pages from BOTH sides of uncommitted hole must be captured");

            // Confirm atomic reset cleared all dirty bits with zero extra ResetWriteWatch calls.
            dirty.clear();
            assert!(take_written_with_reset_mode(span_a.0, span_a.1, &mut buf, &mut dirty, &mut page, None, false));
            assert!(dirty.is_empty(), "atomic WRITE_WATCH_FLAG_RESET must leave zero dirty pages");

            // Now prove `take_written_with_fallback` recovers cleanly if given an invalid bridged
            // span that spans past `alloc_a` into a separate plain (non-write-watch) reservation.
            let plain = VirtualAlloc(std::ptr::null(), 64 * 1024, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(plain, 0);
            let bad_lo = c0.min(plain);
            let bad_hi = (c1 + 2 * MB).max(plain + 64 * 1024);
            // Write fresh dirty pages on both sides of `alloc_a` AND `alloc_b`.
            let p_a0 = c0 + 4 * PAGE;
            let p_a1 = c1 + 6 * PAGE;
            (p_a0 as *mut u8).write_volatile(0xA5);
            (p_a1 as *mut u8).write_volatile(0xB6);
            dirty.clear();
            let mut m_fb = WatchMeasurement::default();
            // The bridged call across `alloc_a` + `plain` fails in `GetWriteWatch`, triggering
            // `scan_coalesced_or_fallback` over `sub_ranges` -> captures BOTH `p_a0` and `p_a1`!
            let ok_fb = take_written_with_fallback(
                bad_lo,
                bad_hi - bad_lo,
                &[(c0, 2 * MB), (c1, 2 * MB)],
                &mut buf,
                &mut dirty,
                &mut page,
                Some(&mut m_fb),
            );
            assert!(ok_fb, "fallback over valid sub-ranges must succeed after invalid bridged span fails");
            assert!(m_fb.calls >= 3, "expected failed bridged call + 2 sub-range fallback calls, got {}", m_fb.calls);
            dirty.sort_unstable();
            assert_eq!(dirty, vec![p_a0, p_a1], "fallback must capture dirty pages from both valid sub-ranges");

            VirtualFree(plain as *mut c_void, 0, MEM_RELEASE);
            VirtualFree(alloc_b as *mut c_void, 0, MEM_RELEASE);
            VirtualFree(alloc_a as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

//! Walking the watched pages ahead of the submit that needs them.
use super::*;

/// `UCL_LOOK_AHEAD=ms` (off unless given): a thread takes the written pages of the hot blocks every
/// so many milliseconds while the title submits. They are dirty by UCL's account from then on
/// (`AHEAD`): the next submit takes them with what its own look finds, and one whose lists were
/// closed before such a round began needs no look (`UCL_LOOK_SKIP`). A look's time goes up with the
/// pages it takes – each is a page-table entry changed and flushed on every core, ~0.5 µs with the
/// title's threads running – and a retail title's world had ~8,000 a look: 5 ms on the thread that
/// submits.
pub(super) fn look_ahead() -> Option<std::time::Duration> {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *MS.get_or_init(|| std::env::var("UCL_LOOK_AHEAD").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    (ms > 0 && hot_looks()).then(|| std::time::Duration::from_millis(ms))
}

/// pages found ahead of the next submit
pub(super) static AHEAD: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// one look, or a piece of the thread's, at a time: what the one before was told is in `AHEAD` or in
/// its submit's hands when the next one asks
pub(super) static ONE_LOOK: Mutex<()> = Mutex::new(());
/// when the last submit came (`now_us`; the thread rests while there are none)
pub(super) static LAST_SUBMIT: AtomicU64 = AtomicU64::new(0);

/// The written pages of `[at, at + len)` taken into `ahead`: how many.
#[cfg(test)]
pub(super) unsafe fn take_piece(at: usize, len: usize, buf: &mut [*mut c_void], ahead: &Mutex<Vec<usize>>) -> usize {
    take_piece_in(at, len, &[], buf, ahead)
}

unsafe fn take_piece_in(
    at: usize,
    len: usize,
    ranges: &[(usize, usize)],
    buf: &mut [*mut c_void],
    ahead: &Mutex<Vec<usize>>,
) -> usize {
    let (mut found, mut page) = (Vec::new(), 0x1000u32);
    {
        let _one = ONE_LOOK.lock().unwrap_or_else(|e| e.into_inner());
        LOOKING.store(true, Ordering::Release);
        take_written_with_fallback(at, len, ranges, buf, &mut found, &mut page, None);
        LOOKING.store(false, Ordering::Release);
        ahead.lock().unwrap().extend_from_slice(&found);
    }
    keep_hot_at(&found, std::time::Instant::now(), super::super::present::frames());
    found.len()
}

/// The written pages of all hot blocks, in pieces (a submit's look waits for one at most).
unsafe fn take_round(buf: &mut [*mut c_void]) -> usize {
    const PIECE: usize = 64 << 20;
    // (frame before `began`: guarantees `began` is never earlier than `frame`'s start,
    // and both precede asking for ranges so memory new after that is not in the round)
    let frame = super::super::present::activity().0;
    let hot_frame = super::super::present::frames();
    let began = now_us();
    let Some((ranges, all)) = last_watch_ranges() else { return 0 };
    let mut n = 0;
    for (base, size) in hot_runs_at(&ranges, std::time::Instant::now(), hot_frame).0 {
        for at in (base..base + size).step_by(PIECE) {
            n += take_piece_in(at, PIECE.min(base + size - at), ranges.as_slice(), buf, &AHEAD);
        }
    }
    // (memory new since the last look: that one's ranges are made again by the next submit's, and
    // it does not stand for this round)
    if all {
        note_look_began(began, frame);
    }
    n
}

pub(super) fn start_look_ahead() {
    let Some(pause) = look_ahead() else { return };
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        crate::xlog_info!("D3D12.X: UCL_LOOK_AHEAD: a thread takes the written pages every {} ms between the submits", pause.as_millis());
        let _ = std::thread::Builder::new().name("ucl-look-ahead".into()).spawn(move || {
            crate::hle::thread_priority::boost_xcl_frame_thread("ucl-look-ahead");
            let mut buf: Vec<*mut c_void> = vec![std::ptr::null_mut(); WATCH_BUF_LEN];
            let (mut rounds, mut pages, mut us, mut longest) = (0u64, 0u64, 0u64, 0u64);
            loop {
                std::thread::sleep(pause);
                if now_us().saturating_sub(LAST_SUBMIT.load(Ordering::Relaxed)) > 200_000 {
                    continue;
                }
                let t = std::time::Instant::now();
                let n = unsafe { take_round(&mut buf) };
                let took = t.elapsed().as_micros() as u64;
                (rounds, pages, us, longest) = (rounds + 1, pages + n as u64, us + took, longest.max(took));
                if rounds % 4096 == 0 {
                    crate::xlog_info!(
                        "D3D12.X: {rounds} rounds ahead of the submits so far; the last 4096: {} pages and {:.2} ms each on average, the longest {:.1} ms",
                        pages / 4096,
                        us as f64 / 4096e3,
                        longest as f64 / 1e3
                    );
                    (pages, us, longest) = (0, 0, 0);
                }
            }
        });
    });
}

/// Minimum hot-run count before `take_hot` dispatches across the parallel `GetWriteWatch` pool.
pub(super) const PARALLEL_MIN_RUNS: usize = 4;
/// Range-count threshold where even smaller multi-allocation batches (`>= 16 MiB`) fan out across
/// the parallel `GetWriteWatch` pool (used by both `take_hot` and full `take_call_ranges`).
pub(super) const PARALLEL_CALL_MIN_RUNS: usize = 16;
/// Minimum total covered hot bytes before `take_hot` dispatches across the parallel pool (64 MiB).
pub(super) const PARALLEL_MIN_BYTES: usize = 64 << 20;
/// Minimum bytes offloaded to background workers so waking workers pays for itself (8 MiB).
pub(super) const MIN_WORKER_OFFLOAD_BYTES: usize = 8 << 20;
/// Maximum concurrent threads participating in parallel `take_hot` (caller + up to 3 workers).
pub(super) const MAX_WATCH_THREADS: usize = 4;
const MAX_WATCH_WORKERS: usize = MAX_WATCH_THREADS - 1;
/// Default total threads when parallel `take_hot` is enabled (caller + 2 persistent workers).
pub(super) const DEFAULT_WATCH_THREADS: usize = 3;
/// Whether parallel `take_hot` defaults on when `UCL_WATCH_PARALLEL` is unset on native Windows.
pub(super) const DEFAULT_WATCH_PARALLEL: bool = true;

/// Resolve total parallel `GetWriteWatch` threads for `take_hot` (`1` = sequential, `2..=4` =
/// caller + persistent workers). Windows only (`under_wine == true` always stays sequential).
pub(super) fn watch_parallel_threads_for(
    env: Option<&str>,
    under_wine: bool,
    default_on: bool,
) -> usize {
    if under_wine {
        return 1;
    }
    match env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => 1,
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => {
            DEFAULT_WATCH_THREADS
        }
        Some(v) => match v.parse::<usize>() {
            Ok(0) => 1,
            Ok(n) => n.clamp(2, MAX_WATCH_THREADS),
            Err(_) => DEFAULT_WATCH_THREADS,
        },
        None => {
            if default_on {
                DEFAULT_WATCH_THREADS
            } else {
                1
            }
        }
    }
}

fn watch_parallel_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        if cores < 2 {
            return 1;
        }
        let configured = watch_parallel_threads_for(
            std::env::var("UCL_WATCH_PARALLEL").ok().as_deref(),
            crate::util::under_wine(),
            DEFAULT_WATCH_PARALLEL,
        );
        configured.min(cores)
    })
}

/// Whether `runs` satisfies all parallel dispatch preconditions: multi-thread requested, enough
/// runs/bytes (`>= 4` runs & `>= 64 MiB`, OR `>= 16` runs & `>= 16 MiB`), at least 2 distinct OS
/// `VirtualAlloc` allocation groups (Windows `GetWriteWatch` locks per-VAD, so splitting one
/// allocation across threads degrades latency), and strictly sorted/disjoint address spans so
/// workers can never race on overlapping `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` regions.
pub(super) fn should_parallelize_runs(
    runs: &[(usize, usize)],
    alloc_groups: &[std::ops::Range<usize>],
    total_bytes: usize,
    max_threads: usize,
) -> bool {
    let enough_work = (runs.len() >= PARALLEL_MIN_RUNS && total_bytes >= PARALLEL_MIN_BYTES)
        || (runs.len() >= PARALLEL_CALL_MIN_RUNS && total_bytes >= MIN_WORKER_OFFLOAD_BYTES * 2);
    max_threads >= 2
        && enough_work
        && alloc_groups.len() >= 2
        && runs.windows(2).all(|w| w[0].0.saturating_add(w[0].1) <= w[1].0)
}

/// Assign whole per-allocation index groups (`alloc_groups` over `runs`) across up to
/// `max_buckets` thread buckets using Longest-Processing-Time-First (LPT) byte-weighted bin
/// packing. Guarantees:
/// - Never splits a single OS `VirtualAlloc` allocation across two threads (zero per-VAD kernel
///   lock contention on Windows 11).
/// - Bucket 0 (calling thread) always takes the heaviest allocation with zero wakeup latency.
/// - Returns `0` (fall back to sequential) if fewer than 2 buckets are used, if `alloc_groups`
///   does not partition `0..runs.len()` losslessly, or if worker offload is `< MIN_WORKER_OFFLOAD_BYTES`.
pub(super) fn assign_alloc_groups_lpt(
    runs: &[(usize, usize)],
    alloc_groups: &[std::ops::Range<usize>],
    max_buckets: usize,
    out_buckets: &mut [Vec<std::ops::Range<usize>>; MAX_WATCH_THREADS],
) -> usize {
    assign_alloc_groups_for_pool(runs, alloc_groups, max_buckets, out_buckets, None)
}

fn assign_alloc_groups_for_pool(
    runs: &[(usize, usize)],
    alloc_groups: &[std::ops::Range<usize>],
    max_buckets: usize,
    out_buckets: &mut [Vec<std::ops::Range<usize>>; MAX_WATCH_THREADS],
    mut queue: Option<&mut VadQueue>,
) -> usize {
    if let Some(q) = queue.as_deref_mut() {
        q.active = false;
    }
    for b in out_buckets.iter_mut() {
        b.clear();
    }
    let num_buckets = max_buckets.min(MAX_WATCH_THREADS).min(alloc_groups.len());
    if num_buckets < 2 || runs.is_empty() {
        return 0;
    }
    let mut covered_runs = 0usize;
    let mut prev_end = 0usize;
    let mut queue = queue.filter(|_| num_buckets == 3 && alloc_groups.len() >= 12);
    let mut group_order = if let Some(q) = queue.as_deref_mut() {
        let mut order = std::mem::take(&mut q.order);
        order.clear();
        order.reserve(alloc_groups.len());
        order
    } else {
        Vec::with_capacity(alloc_groups.len())
    };
    for (idx, g) in alloc_groups.iter().enumerate() {
        // A matching sum of lengths alone can hide a hole and a duplicate reset.
        if g.start != covered_runs || g.start >= g.end || g.end > runs.len() {
            return 0;
        }
        // Even disjoint bytes on different workers must not share a reset page.
        if (runs[g.start].0 & !0xfff) < prev_end {
            return 0;
        }
        covered_runs = g.end;
        let mut bytes = 0usize;
        for &(base, size) in &runs[g.clone()] {
            if size == 0 || base < prev_end { return 0; }
            let Some(end) = base.checked_add(size) else { return 0 };
            prev_end = end;
            bytes = bytes.saturating_add(size);
        }
        group_order.push((bytes, idx));
    }
    if covered_runs != runs.len() {
        return 0;
    }
    // Descending by byte weight, ascending by group index on ties (deterministic).
    group_order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    if let Some(q) = queue.as_deref_mut() {
        // Rebuild every range and every completion slot, even after a panic,
        // a remap at the same address, or a batch of exactly the same shape.
        q.slots.clear();
        q.slots.resize_with(alloc_groups.len(), VadSlot::default);
    }
    let mut bucket_bytes = [0usize; MAX_WATCH_THREADS];
    for &(bytes, g_idx) in &group_order {
        let mut best_b = 0usize;
        for b in 1..num_buckets {
            if bucket_bytes[b] < bucket_bytes[best_b] {
                best_b = b;
            }
        }
        out_buckets[best_b].push(alloc_groups[g_idx].clone());
        if let Some(q) = queue.as_deref_mut() {
            q.slots[g_idx].runs = alloc_groups[g_idx].clone();
            q.slots[g_idx].bucket = best_b;
        }
        bucket_bytes[best_b] = bucket_bytes[best_b].saturating_add(bytes);
    }

    let worker_bytes: usize = bucket_bytes[1..num_buckets]
        .iter()
        .fold(0usize, |acc, &b| acc.saturating_add(b));
    if worker_bytes < MIN_WORKER_OFFLOAD_BYTES {
        for b in out_buckets.iter_mut() {
            b.clear();
        }
        return 0;
    }
    if let Some(q) = queue {
        let bytes = bucket_bytes[0].saturating_add(worker_bytes);
        let largest = group_order[0].0;
        q.order = group_order;
        if bytes >= PARALLEL_MIN_BYTES && largest < bytes - largest {
            // All buckets are populated (positive weights, at least 12 groups).
            // Merge walks slots in VA order, so no per-bucket sort is needed.
            q.next.store(0, std::sync::atomic::Ordering::Relaxed);
            q.active = true;
            return num_buckets;
        }
    }
    // Keep each thread's assigned allocations sorted in ascending virtual-address order.
    let mut used = 0usize;
    for b in out_buckets.iter_mut().take(num_buckets) {
        if !b.is_empty() {
            b.sort_unstable_by_key(|r| r.start);
            used += 1;
        }
    }
    if used < 2 { 0 } else { used }
}

#[derive(Default)]
struct WatchWorkerOutput {
    dirty: Vec<usize>,
    deep_calls: Vec<(std::time::Duration, usize, usize)>,
    calls: u64,
    page: u32,
}

fn vad_queue_requested(value: Option<&str>) -> bool {
    value == Some("1")
}

fn vad_queue_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        vad_queue_requested(std::env::var("UCL_WATCH_VAD_QUEUE").ok().as_deref())
            && !crate::util::under_wine()
    })
}

// One result descriptor per allocation. The vectors themselves belong to the
// caller and persistent workers, and survive the batch. No borrowed pointers.
#[derive(Default)]
struct VadSpan {
    owner: usize,
    dirty: std::ops::Range<usize>,
    deep: std::ops::Range<usize>,
    page: u32,
}

#[derive(Default)]
struct VadSlot {
    runs: std::ops::Range<usize>,
    bucket: usize,
    result: std::sync::OnceLock<VadSpan>,
}

#[derive(Default)]
struct VadQueue {
    next: std::sync::atomic::AtomicUsize,
    order: Vec<(usize, usize)>,
    slots: Vec<VadSlot>,
    active: bool,
}

impl VadQueue {
    fn drain(&self, mut scan: impl FnMut(std::ops::Range<usize>) -> VadSpan) {
        // The atomic only allocates unique job IDs. OnceLock publishes offsets.
        // Never retry a claimed reset, even after a worker panic.
        while let Some(&(_, idx)) =
            self.order.get(self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
        {
            let slot = &self.slots[idx];
            assert!(slot.result.set(scan(slot.runs.clone())).is_ok());
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn scan(
        &self,
        owner: usize,
        runs: &[(usize, usize)],
        ranges: &[(usize, usize)],
        buf: &mut [*mut c_void],
        dirty: &mut Vec<usize>,
        log: &mut Vec<(std::time::Duration, usize, usize)>,
        mut measurement: Option<&mut WatchMeasurement>,
        deep: bool,
    ) {
        dirty.clear();
        log.clear();
        self.drain(|slice| {
            let first = dirty.len();
            let start = log.len();
            let mut page = 0;
            for &(base, size) in &runs[slice] {
                unsafe {
                    take_written_with_fallback_recorded(
                        base, size, ranges, buf, dirty, &mut page, measurement.as_deref_mut(),
                        deep.then_some(&mut *log),
                    );
                }
            }
            VadSpan { owner, dirty: first..dirty.len(), deep: start..log.len(), page }
        });
    }

    fn merge(
        &self,
        caller: &WatchWorkerOutput,
        workers: &[WatchWorkerOutput],
        dirty: &mut Vec<usize>,
        page: &mut u32,
        mut report: impl FnMut(std::time::Duration, usize, usize),
    ) {
        // Exactly three LPT buckets. Slots already follow increasing VA.
        for bucket in 0..=workers.len() {
            for slot in &self.slots {
                if slot.bucket != bucket {
                    continue;
                }
                let span = slot.result.get().expect("missing VAD result");
                let out = if span.owner == 0 { caller } else { &workers[span.owner - 1] };
                dirty.extend_from_slice(&out.dirty[span.dirty.clone()]);
                if span.page != 0 {
                    *page = span.page;
                }
                for &(took, bytes, pages) in &out.deep_calls[span.deep.clone()] {
                    report(took, bytes, pages);
                }
            }
        }
    }
}

#[cfg(test)]
mod vad_queue_tests {
    use super::*;

    fn plan(sizes_mib: &[usize], threads: usize, enabled: bool) -> Option<VadQueue> {
        let runs: Vec<_> = sizes_mib.iter().enumerate()
            .map(|(i, &size)| (i * (128 << 20), size << 20)).collect();
        let groups: Vec<_> = (0..runs.len()).map(|i| i..i + 1).collect();
        let mut buckets = std::array::from_fn(|_| Vec::new());
        let mut q = VadQueue::default();
        let used = assign_alloc_groups_for_pool(
            &runs, &groups, threads, &mut buckets, enabled.then_some(&mut q),
        );
        (used == 3 && q.active).then_some(q)
    }

    #[test]
    fn exact_opt_in_and_dispatch_boundaries() {
        for v in [None, Some(""), Some("0"), Some("true"), Some(" 1"), Some("2")] {
            assert!(!vad_queue_requested(v));
        }
        assert!(vad_queue_requested(Some("1")));
        assert!(plan(&[8; 12], 3, false).is_none());
        assert!(plan(&[], 3, true).is_none());
        assert!(plan(&[0; 12], 3, true).is_none());
        assert!(plan(&[8; 11], 3, true).is_none());
        let mut sizes = [5; 12];
        sizes[0] = 8; // 63 MiB
        assert!(plan(&sizes, 3, true).is_none());
        sizes[0] = 9;
        assert!(plan(&sizes, 3, true).is_some());
        sizes[0] = 55; // exactly half
        assert!(plan(&sizes, 3, true).is_none());
        sizes[0] = 90;
        assert!(plan(&sizes, 3, true).is_none());
        for actual_threads in [0, 1, 2, 4] {
            assert!(plan(&[8; 12], actual_threads, true).is_none());
        }
    }

    #[test]
    fn whole_groups_once_and_reports_in_lpt_order() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let runs: Vec<_> = (0..24).map(|i| (i * (4 << 20), 4 << 20)).collect();
        let groups: Vec<_> = (0..12).map(|i| 2 * i..2 * i + 2).collect();
        let mut buckets = std::array::from_fn(|_| Vec::new());
        let active = assign_alloc_groups_lpt(&runs, &groups, 3, &mut buckets);
        assert_eq!(active, 3);
        let expected: Vec<_> = buckets.iter().flatten().cloned().flatten().collect();
        assert_ne!(expected, (0..24).collect::<Vec<_>>());

        let mut q = VadQueue::default();
        assert_eq!(assign_alloc_groups_for_pool(&runs, &groups, 3, &mut buckets, Some(&mut q)), 3);
        assert!(q.active);
        let seen: Vec<_> = (0..24).map(|_| AtomicUsize::new(0)).collect();
        let work = |owner: usize| {
            q.drain(|slice| {
                assert_eq!(slice.len(), 2);
                assert_eq!(slice.start % 2, 0);
                for i in slice.clone() {
                    seen[i].fetch_add(1, Ordering::Relaxed);
                }
                VadSpan {
                    owner,
                    dirty: slice.clone(),
                    deep: slice.clone(),
                    page: slice.end as u32,
                }
            });
        };
        std::thread::scope(|s| {
            s.spawn(|| work(1));
            s.spawn(|| work(2));
            work(0);
        });
        work(0);
        assert!(seen.iter().all(|n| n.load(Ordering::Relaxed) == 1));
        let fixture = || WatchWorkerOutput {
            dirty: (100..124).collect(),
            deep_calls: (0..24).map(|i| (std::time::Duration::ZERO, i, 1)).collect(),
            ..Default::default()
        };
        let mut dirty = vec![42];
        let mut page = 0;
        let mut deep = Vec::new();
        q.merge(&fixture(), &[fixture(), fixture()], &mut dirty, &mut page, |_, i, n| deep.push((i, n)));
        assert_eq!(dirty[0], 42);
        assert_eq!(dirty[1..], expected.iter().map(|&i| i + 100).collect::<Vec<_>>());
        assert_eq!(deep, expected.iter().map(|&i| (i, 1)).collect::<Vec<_>>());
        assert_eq!(page, *expected.last().unwrap() as u32 + 1);
    }

    #[test]
    fn panic_does_not_repeat_a_claim_or_poison_the_next_plan() {
        let mut q = plan(&[8; 12], 3, true).unwrap();
        let failed = std::panic::catch_unwind(|| q.drain(|_| panic!("synthetic worker panic")));
        assert!(failed.is_err());
        let mut left = 0;
        q.drain(|_| {
            left += 1;
            VadSpan::default()
        });
        assert_eq!(left, 11);
        assert_eq!(q.slots.iter().filter(|s| s.result.get().is_none()).count(), 1);
        let previous = (q.slots.as_ptr(), q.order.as_ptr());
        let runs: Vec<_> = (0..12).map(|i| (i * (16 << 20), (i + 1) << 20)).collect();
        let groups: Vec<_> = (0..12).map(|i| i..i + 1).collect();
        let mut buckets = std::array::from_fn(|_| Vec::new());
        assert_eq!(assign_alloc_groups_for_pool(&runs, &groups, 3, &mut buckets, Some(&mut q)), 3);
        assert!(q.active);
        assert_eq!(previous, (q.slots.as_ptr(), q.order.as_ptr()));
        assert!(q.slots.iter().all(|s| s.result.get().is_none()));
        let mut order = Vec::new();
        q.drain(|slice| {
            order.push(slice.start);
            VadSpan::default()
        });
        assert_eq!(order, (0..12).rev().collect::<Vec<_>>());

        // Reusing the same allocation count must not revive a stale active flag.
        let mut dominated = runs.clone();
        dominated[11].1 = 128 << 20;
        assert_eq!(assign_alloc_groups_for_pool(&dominated, &groups, 3, &mut buckets, Some(&mut q)), 3);
        assert!(!q.active);
        assert_eq!(assign_alloc_groups_for_pool(&[], &[], 3, &mut buckets, Some(&mut q)), 0);
        assert!(!q.active);
    }
}

#[derive(Clone, Copy)]
struct WatchBatch {
    queued: bool,
    runs_ptr: *const (usize, usize),
    runs_len: usize,
    ranges_ptr: *const (usize, usize),
    ranges_len: usize,
    measure: bool,
    deep: bool,
}

// SAFETY: pointers in `WatchBatch` reference immutable slices borrowed by `WatchPool::execute`,
// which blocks until `state.pending == 0` in all paths (including unwind) before returning.
unsafe impl Send for WatchBatch {}

struct WatchPoolState {
    gen: u64,
    pending: usize,
    panicked: bool,
    shutdown: bool,
    batch: Option<WatchBatch>,
    cached_queue: Option<Arc<VadQueue>>,
    queued_output: WatchWorkerOutput,
    buckets: [Vec<std::ops::Range<usize>>; MAX_WATCH_THREADS],
    worker_active: [bool; MAX_WATCH_WORKERS],
    outputs: [WatchWorkerOutput; MAX_WATCH_WORKERS],
}

struct WatchPoolShared {
    state: Mutex<WatchPoolState>,
    start: std::sync::Condvar,
    done: std::sync::Condvar,
}

/// Persistent lightweight worker pool (`ucl-watch-w0`, `ucl-watch-w1`, ...) for parallel
/// multi-region `GetWriteWatch` calls in `take_hot`. Each worker retains its own reusable
/// `WATCH_BUF_LEN` (`65536`-slot) scratch buffer and output vector so steady-state looks allocate
/// zero heap memory.
pub(super) struct WatchPool {
    shared: Arc<WatchPoolShared>,
    one: Mutex<()>,
    worker_count: usize,
    handles: Vec<std::thread::JoinHandle<()>>,
}

const WATCH_WORKER_NAMES: [&str; MAX_WATCH_WORKERS] = [
    "ucl-watch-w0",
    "ucl-watch-w1",
    "ucl-watch-w2",
];

impl WatchPool {
    pub(super) fn new(workers: usize) -> Option<Self> {
        let target = workers.min(MAX_WATCH_WORKERS);
        if target == 0 {
            return None;
        }
        let shared = Arc::new(WatchPoolShared {
            state: Mutex::new(WatchPoolState {
                gen: 0,
                pending: 0,
                panicked: false,
                shutdown: false,
                batch: None,
                cached_queue: None,
                queued_output: WatchWorkerOutput::default(),
                buckets: std::array::from_fn(|_| Vec::new()),
                worker_active: [false; MAX_WATCH_WORKERS],
                outputs: std::array::from_fn(|_| WatchWorkerOutput::default()),
            }),
            start: std::sync::Condvar::new(),
            done: std::sync::Condvar::new(),
        });
        let mut handles = Vec::with_capacity(target);
        for (worker_idx, &thread_name) in WATCH_WORKER_NAMES.iter().enumerate().take(target) {
            let s = Arc::clone(&shared);
            match std::thread::Builder::new().name(thread_name.into()).spawn(move || {
                watch_worker_loop(worker_idx, thread_name, s);
            }) {
                Ok(h) => handles.push(h),
                Err(_) => break,
            }
        }
        if handles.is_empty() {
            return None;
        }
        let worker_count = handles.len();
        Some(Self {
            shared,
            one: Mutex::new(()),
            worker_count,
            handles,
        })
    }

    /// Execute `take_written_with_fallback` over whole per-allocation groups of `runs` packed
    /// across the calling thread and up to `max_threads - 1` persistent workers. Returns `true`
    /// if dispatched in parallel, or `false` if caller should fall back to sequential execution.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn execute(
        &self,
        runs: &[(usize, usize)],
        alloc_groups: &[std::ops::Range<usize>],
        ranges: &[(usize, usize)],
        buf: &mut [*mut c_void],
        dirty: &mut Vec<usize>,
        page: &mut u32,
        measurement: Option<&mut WatchMeasurement>,
        max_threads: usize,
    ) -> bool {
        let total_threads = max_threads.min(self.worker_count + 1);
        if total_threads < 2 || alloc_groups.len() < 2 {
            return false;
        }
        let _one = match self.one.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        let measure = measurement.is_some();
        let deep = super::super::write_watch_stats::deep();
        let batch_t0 = measure.then(std::time::Instant::now);
        let (active_workers, caller_slices, queue, mut queued_output) = {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let WatchPoolState { cached_queue, buckets, .. } = &mut *st;
            // Keep the original static branch if the cache cannot be borrowed
            // exclusively. No mutation of an Arc still held by another thread.
            let scratch = if total_threads == 3 && alloc_groups.len() >= 12 && vad_queue_enabled() {
                Arc::get_mut(cached_queue.get_or_insert_with(|| Arc::new(VadQueue::default())))
            } else {
                None
            };
            let (num_buckets, queued) = if let Some(q) = scratch {
                let n = assign_alloc_groups_for_pool(runs, alloc_groups, total_threads, buckets, Some(&mut *q));
                (n, q.active)
            } else {
                (assign_alloc_groups_lpt(runs, alloc_groups, total_threads, buckets), false)
            };
            let queue = if queued { cached_queue.clone() } else { None };
            if num_buckets < 2 {
                return false;
            }
            let active_workers = num_buckets - 1;
            let queued_output = if queued {
                std::mem::take(&mut st.queued_output)
            } else {
                WatchWorkerOutput::default()
            };
            let caller_slices = std::mem::take(&mut st.buckets[0]);
            st.panicked = false;
            st.batch = Some(WatchBatch {
                queued,
                runs_ptr: runs.as_ptr(),
                runs_len: runs.len(),
                ranges_ptr: ranges.as_ptr(),
                ranges_len: ranges.len(),
                measure,
                deep,
            });
            st.pending = active_workers;
            for w in 0..self.worker_count {
                st.worker_active[w] = w < active_workers;
            }
            st.gen = st.gen.wrapping_add(1);
            (active_workers, caller_slices, queue, queued_output)
        };
        self.shared.start.notify_all();

        // Static path scans bucket 0. Queue participants claim whole allocations.
        let mut caller_m = measure.then(WatchMeasurement::default);
        let caller_ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Some(q) = &queue {
                unsafe {
                    q.scan(
                        0, runs, ranges, buf, &mut queued_output.dirty, &mut queued_output.deep_calls,
                        caller_m.as_mut(), deep,
                    );
                }
                return;
            }
            for slice in &caller_slices {
                for &(base, size) in &runs[slice.clone()] {
                    take_written_with_fallback(
                        base,
                        size,
                        ranges,
                        buf,
                        dirty,
                        page,
                        caller_m.as_mut(),
                    );
                }
            }
        }));

        // Always join every dispatched worker before releasing borrowed `runs` / `ranges`.
        let mut total_calls = caller_m.map_or(0, |m| m.calls);
        let worker_panicked;
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.pending > 0 {
                st = self.shared.done.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.buckets[0] = caller_slices;
            st.batch = None;
            if queue.is_some() {
                st.queued_output = queued_output;
            }
            worker_panicked = st.panicked;
            if caller_ran.is_ok() && !worker_panicked {
                if let Some(q) = &queue {
                    let workers = &st.outputs[..active_workers];
                    total_calls += workers.iter().map(|out| out.calls).sum::<u64>();
                    q.merge(
                        &st.queued_output, workers, dirty, page, super::super::write_watch_stats::watch_call,
                    );
                } else {
                    for w in 0..active_workers {
                        let out = &mut st.outputs[w];
                        dirty.extend_from_slice(&out.dirty);
                        out.dirty.clear();
                        if out.page != 0 {
                            *page = out.page;
                        }
                        total_calls += out.calls;
                        out.calls = 0;
                        if deep {
                            for (took, bytes, pages) in out.deep_calls.drain(..) {
                                super::super::write_watch_stats::watch_call(took, bytes, pages);
                            }
                        } else {
                            out.deep_calls.clear();
                        }
                    }
                }
            }
        }
        if let Err(panic) = caller_ran {
            std::panic::resume_unwind(panic);
        }
        if worker_panicked {
            panic!("watch_pool: GetWriteWatch worker panicked");
        }
        if let (Some(m), Some(t0)) = (measurement, batch_t0) {
            m.calls += total_calls;
            m.pooled += 1;
            m.helpers += active_workers as u64;
            m.elapsed_ns = m
                .elapsed_ns
                .saturating_add(t0.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        }
        true
    }
}

impl Drop for WatchPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
        }
        self.shared.start.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn watch_worker_loop(worker_idx: usize, thread_name: &'static str, shared: Arc<WatchPoolShared>) {
    crate::hle::thread_priority::boost_xcl_frame_thread(thread_name);
    let mut buf: Vec<*mut c_void> = vec![std::ptr::null_mut(); WATCH_BUF_LEN];
    let mut seen = 0u64;
    loop {
        let (my_slices, batch, mut local_dirty, mut local_deep, queue) = {
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if st.shutdown {
                    return;
                }
                if st.gen != seen {
                    seen = st.gen;
                    if st.worker_active[worker_idx] {
                        st.worker_active[worker_idx] = false;
                        let batch = st.batch.expect("watch batch");
                        let slices = std::mem::take(&mut st.buckets[worker_idx + 1]);
                        let dirty = std::mem::take(&mut st.outputs[worker_idx].dirty);
                        let deep = std::mem::take(&mut st.outputs[worker_idx].deep_calls);
                        let queue = if batch.queued { st.cached_queue.clone() } else { None };
                        break (slices, batch, dirty, deep, queue);
                    }
                }
                st = shared.start.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };
        local_dirty.clear();
        local_deep.clear();
        let mut local_page = 0u32;
        let mut local_m = batch.measure.then(WatchMeasurement::default);
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            let runs = std::slice::from_raw_parts(batch.runs_ptr, batch.runs_len);
            let ranges = std::slice::from_raw_parts(batch.ranges_ptr, batch.ranges_len);
            if let Some(q) = &queue {
                q.scan(
                    worker_idx + 1, runs, ranges, &mut buf, &mut local_dirty, &mut local_deep,
                    local_m.as_mut(), batch.deep,
                );
                return;
            }
            for slice in &my_slices {
                for &(base, size) in &runs[slice.clone()] {
                    take_written_with_fallback_recorded(
                        base,
                        size,
                        ranges,
                        &mut buf,
                        &mut local_dirty,
                        &mut local_page,
                        local_m.as_mut(),
                        batch.deep.then_some(&mut local_deep),
                    );
                }
            }
        }));
        // Relinquish this generation before the last completion releases the caller.
        drop(queue);
        let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if ran.is_err() {
            st.panicked = true;
        }
        st.buckets[worker_idx + 1] = my_slices;
        let out = &mut st.outputs[worker_idx];
        out.dirty = local_dirty;
        out.deep_calls = local_deep;
        out.calls = local_m.map_or(0, |m| m.calls);
        out.page = local_page;
        st.pending -= 1;
        if st.pending == 0 {
            shared.done.notify_one();
        }
    }
}

fn global_watch_pool(total_threads: usize) -> Option<&'static WatchPool> {
    if total_threads < 2 {
        return None;
    }
    static POOL: std::sync::OnceLock<Option<WatchPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| WatchPool::new(total_threads - 1)).as_ref()
}

/// Sequential execution of `take_written_with_fallback` over `runs`.
pub(super) unsafe fn take_runs_sequential(
    runs: &[(usize, usize)],
    ranges: &[(usize, usize)],
    buf: &mut [*mut c_void],
    dirty: &mut Vec<usize>,
    page: &mut u32,
    mut measurement: Option<&mut WatchMeasurement>,
) {
    for &(base, size) in runs {
        take_written_with_fallback(base, size, ranges, buf, dirty, page, measurement.as_deref_mut());
    }
}

/// RAII guard keeping `LOOKING` set for the exact span of `take_hot`'s `GetWriteWatch` calls.
struct LookingGuard;

impl LookingGuard {
    fn enter() -> Self {
        LOOKING.store(true, Ordering::Release);
        Self
    }
}

impl Drop for LookingGuard {
    fn drop(&mut self) {
        LOOKING.store(false, Ordering::Release);
    }
}

/// Execute `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` across full `call_ranges` (when
/// `hot_looks()` is disabled), fanning out over the parallel worker pool when `call_ranges.len()
/// >= PARALLEL_CALL_MIN_RUNS` across `>= 2` OS allocations with zero missed dirty pages.
pub(super) unsafe fn take_call_ranges(
    ranges: &Arc<Vec<(usize, usize)>>,
    call_ranges: &[(usize, usize)],
    buf: &mut [*mut c_void],
    dirty: &mut Vec<usize>,
    page: &mut u32,
    mut measurement: Option<&mut WatchMeasurement>,
) -> (usize, usize) {
    let covered: usize = call_ranges.iter().map(|r| r.1).sum();
    let threads = watch_parallel_threads();
    let ran_parallel = if threads >= 2 && call_ranges.len() >= PARALLEL_CALL_MIN_RUNS {
        let alloc_regions = alloc_regions_snapshot();
        let alloc_groups = group_runs_by_alloc(call_ranges, &alloc_regions);
        if should_parallelize_runs(call_ranges, &alloc_groups, covered, threads) {
            global_watch_pool(threads).is_some_and(|pool| {
                pool.execute(
                    call_ranges,
                    &alloc_groups,
                    ranges.as_slice(),
                    buf,
                    dirty,
                    page,
                    measurement.as_deref_mut(),
                    threads,
                )
            })
        } else {
            false
        }
    } else {
        false
    };
    if !ran_parallel {
        take_runs_sequential(call_ranges, ranges.as_slice(), buf, dirty, page, measurement);
    }
    (covered, call_ranges.len())
}

/// The written pages of the hot blocks inside `ranges` (see `hot_looks`), storing the sorted
/// disjoint scanned runs into `scanned_runs`. Returns `(covered_bytes, run_count)` submitted to
/// `GetWriteWatch`.
pub(super) unsafe fn take_hot(
    ranges: &Arc<Vec<(usize, usize)>>,
    buf: &mut [*mut c_void],
    dirty: &mut Vec<usize>,
    page: &mut u32,
    mut measurement: Option<&mut WatchMeasurement>,
    scanned_runs: &mut Vec<(usize, usize)>,
) -> (usize, usize) {
    start_walk(ranges);
    let now = std::time::Instant::now();
    let frame = super::super::present::frames();
    let plan = hot_runs_with_groups_at(ranges, now, frame);
    let covered = plan.covered;
    let run_count = plan.runs.len();
    let hot_now = plan.hot_now;
    let first = dirty.len();
    {
        let _looking = LookingGuard::enter();
        let threads = watch_parallel_threads();
        let ran_parallel = if should_parallelize_runs(&plan.runs, &plan.alloc_groups, covered, threads) {
            global_watch_pool(threads).is_some_and(|pool| {
                pool.execute(
                    &plan.runs,
                    &plan.alloc_groups,
                    ranges.as_slice(),
                    buf,
                    dirty,
                    page,
                    measurement.as_deref_mut(),
                    threads,
                )
            })
        } else {
            false
        };
        if !ran_parallel {
            take_runs_sequential(&plan.runs, ranges.as_slice(), buf, dirty, page, measurement.as_deref_mut());
        }
    }
    scanned_runs.clear();
    scanned_runs.extend_from_slice(&plan.runs);
    keep_hot_at(&dirty[first..], now, frame);
    let n = HOT_STATS[0].fetch_add(1, Ordering::Relaxed) + 1;
    let r = HOT_STATS[1].fetch_add(run_count as u64, Ordering::Relaxed) + run_count as u64;
    let bytes = HOT_STATS[2].fetch_add(covered as u64, Ordering::Relaxed) + covered as u64;
    if n.is_power_of_two() && n >= 256 {
        let watched: usize = ranges.iter().map(|r| r.1).sum();
        crate::xlog_info!(
            "D3D12.X: looks for CPU writes: {n} so far, {} runs and {} MB a look on average ({} MB watched in {} ranges); {hot_now} blocks hot now, {} made hot by the walk",
            r / n,
            (bytes / n) >> 20,
            watched >> 20,
            ranges.len(),
            HOT_STATS[3].load(Ordering::Relaxed)
        );
    }
    (covered, run_count)
}

/// Expand GPU-view read ranges (`WindowKind::View`, excluded from `watch_regions`) into their
/// underlying CPU mirror backing pages (`list_x::cpu_at`), while passing non-view UMA ranges
/// through untouched.
pub(super) fn expand_view_reads(u: &crate::gpu::uma::Uma, reads: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let (start, bytes) = super::super::bind::view_span_of(u);
    expand_reads_in(reads, start as usize, bytes as usize, |tile| {
        super::super::list_x::cpu_at(tile as u64) as usize
    })
}

// CPU backing tiles can be scattered in a different order than their GPU aliases.
// Keep ordered reads streaming. On disorder, stop shifting the tail of a large
// vector on every insert. Compact in place when the pending batch doubles the
// number of runs, so repeated aliases cannot build up one entry per lookup.
#[inline]
fn append_expanded_read(
    runs: &mut Vec<(usize, usize)>,
    compact_at: &mut usize,
    at: usize,
    len: usize,
) {
    let Some((lo, hi)) = sparse_read_bounds(at, len) else {
        return;
    };
    let single = runs.len() == 1;
    if let Some((base, size)) = runs.last_mut() {
        if lo >= *base {
            if lo <= *base + *size {
                *size = (*size).max(hi - *base);
                return;
            }
        } else if single && hi >= *base {
            *size = (*base + *size).max(hi) - lo;
            *base = lo;
            return;
        } else if *compact_at == 0 {
            // Still sorted. The original insertion path is cheap for short lists.
            if runs.len() < 96 {
                coalesce_sparse_read_into(runs, at, len);
                return;
            }
            if sparse_reads_cover_range(runs, at, len) {
                return;
            }
            *compact_at = runs.len() * 2;
        }
    }
    runs.push((lo, hi - lo));
    if runs.len() == *compact_at {
        sort_and_merge_runs(runs);
        *compact_at = 0;
    }
}

// A coalesced interval can cover a CPU range followed by a GPU alias.
// Only the part intersecting the alias uses the 64 KiB mirror granularity.
fn expand_reads_in(
    reads: &[(usize, usize)],
    view: usize,
    bytes: usize,
    mut cpu_at: impl FnMut(usize) -> usize,
) -> Vec<(usize, usize)> {
    const TILE: usize = 0x1_0000;
    debug_assert_eq!((view | bytes) % TILE, 0);
    let limit = view.saturating_add(bytes);
    let mut out = Vec::with_capacity(reads.len());
    let mut compact_at = 0;
    for &(at, len) in reads {
        if at == 0 || len == 0 {
            continue;
        }
        let end = at.saturating_add(len);
        let lo = at.max(view);
        let hi = end.min(limit);
        if lo >= hi {
            append_expanded_read(&mut out, &mut compact_at, at, len);
            continue;
        }
        if at < lo {
            append_expanded_read(&mut out, &mut compact_at, at, lo - at);
        }
        let mut tile = lo & !(TILE - 1);
        while tile < hi {
            let cpu = cpu_at(tile);
            if cpu != 0 {
                append_expanded_read(&mut out, &mut compact_at, cpu, TILE);
            }
            let Some(next) = tile.checked_add(TILE) else { break };
            tile = next;
        }
        if hi < end {
            append_expanded_read(&mut out, &mut compact_at, hi, end - hi);
        }
    }
    if compact_at != 0 {
        sort_and_merge_runs(&mut out);
    }
    out
}

#[cfg(test)]
mod consumer_edges {
    use super::*;
    const T: usize = 0x1_0000;
    const P: usize = 0x1000;
    const G: usize = 0x1400_0000;
    const C: usize = 0x0400_0000;
    #[test]
    fn coalesced_root_reads_keep_the_cpu_mirror_after_the_boundary() {
        let mut submitted = Vec::new();
        coalesce_sparse_read_into(&mut submitted, G - 1, 1);
        coalesce_sparse_read_into(&mut submitted, G, 1);
        assert_eq!(submitted, [(G - P, 2 * P)]);
        let expanded = expand_reads_in(&submitted, G, T, |g| {
            assert_eq!(g, G);
            C
        });
        assert_eq!(expanded, [(C, T), (G - P, P)]);
        let watch = [(C, T), (G - P, P)];
        assert_eq!(cold_consumer_runs(&expanded, &watch, &[(G - P, P)]), [(C, T)]);
    }
    #[test]
    fn cold_matches_recoalescing_for_holes_aliases_and_adjacent_allocations() {
        let ranges = [(C, 3 * P), (C + 3 * P, T - 3 * P), (C + 2 * T, 2 * T), (G - T, T)];
        let scanned = [(C + P, P), (C + 2 * T, 5 * P)];
        let reads = [(G + 2 * T, P), (G + P, T), (G - 1, P), (G + 5, 1)];
        let out = expand_reads_in(&reads, G, 4 * T, |g| [C, C, C + 2 * T, C][(g - G) / T]);
        let got = cold_runs_from_sorted(&out, &ranges, &scanned);
        assert_eq!(got, cold_consumer_runs(&out, &ranges, &scanned));
        assert_eq!(got, [(C, P), (C + 2 * P, P), (C + 3 * P, T - 3 * P),
                         (C + 2 * T + 5 * P, T - 5 * P), (G - P, P)]);
    }

    #[test]
    fn cold_spans_match_page_mask_exhaustive() {
        // Adjacent independent allocations. No individual run may cross their boundary.
        for saved in 0u32..256 {
            let scanned: Vec<_> = (0..8).filter(|i| saved & (1 << i) != 0)
                .map(|i| (C + i * P, P)).collect();
            for a in 0..8 {
                for b in a + 1..=8 {
                    let mut expected = Vec::new();
                    for (mut lo, hi) in [(a, b.min(3)), (a.max(3), b)] {
                        while lo < hi {
                            if saved & (1 << lo) != 0 {
                                lo += 1;
                                continue;
                            }
                            let at = lo;
                            while lo < hi && saved & (1 << lo) == 0 {
                                lo += 1;
                            }
                            expected.push((C + at * P, (lo - at) * P));
                        }
                    }
                    let got = cold_runs_from_sorted(&[(C + a * P, (b - a) * P)],
                        &[(C, 3 * P), (C + 3 * P, 5 * P)], &scanned);
                    assert_eq!(got, expected, "saved={saved} a={a} b={b}");
                }
            }
        }
    }

    #[test]
    fn fragmented_backings_match_online_coalescing_and_cold_ranges() {
        const N: usize = 515;
        let aliases: Vec<_> = (0..N)
            .map(|i| match i {
                200..=220 => 0,
                221..=350 => C + T,
                351..=430 => C + (i * 13 % 47) * T + 37,
                _ => C + (N - i) * 2 * T,
            })
            .collect();
        let edge = G + N * T;
        let reads = [(G - 1, N * T + 2), (G, N * T), (C + T, P), (edge - 1, 1)];
        let mut calls = Vec::new();
        let got = expand_reads_in(&reads, G, N * T, |tile| {
            calls.push(tile);
            aliases[(tile - G) / T]
        });
        let tiles = (G..edge).step_by(T);
        assert!(calls.into_iter().eq(tiles.clone().chain(tiles).chain([edge - T])));
        let mut expected = Vec::new();
        coalesce_sparse_read_into(&mut expected, G - 1, 1);
        for &cpu in &aliases {
            coalesce_sparse_read_into(&mut expected, cpu, T);
        }
        coalesce_sparse_read_into(&mut expected, edge, 1);
        assert_eq!(got, expected);
        let watch = [(C, 3 * P), (C + 3 * P, 2 * N * T - 3 * P), (G - P, P), (edge, P)];
        let scanned = [(C + T, P), (C + 4 * T, 3 * P), (G - P, P)];
        assert_eq!(
            cold_runs_from_sorted(&got, &watch, &scanned),
            cold_consumer_runs(&expected, &watch, &scanned)
        );
    }

    #[test]
    fn deferred_reads_preserve_rounding_and_bound_alias_growth() {
        let mut runs = Vec::new();
        let mut compact_at = 0;
        let mut expected = Vec::new();
        let mut push = |at, len| {
            append_expanded_read(&mut runs, &mut compact_at, at, len);
            coalesce_sparse_read_into(&mut expected, at, len);
            assert!(runs.len() <= 2 * 133);
        };
        for i in 0..8192 {
            push(C + (130 - i % 131) * 2 * T + 1, T);
        }
        push(1, 1);
        push(0, T);
        push(C, 0);
        push(usize::MAX - P, T);
        push(usize::MAX - 1, T);
        push(C - 1, 8 * T);
        if compact_at != 0 {
            sort_and_merge_runs(&mut runs);
        }
        assert_eq!(runs, expected);
    }

    #[test]
    fn suffix_retains_page_resolution_and_ordinary_reads_never_resolve_tiles() {
        let edge = G + T;
        let seen = expand_reads_in(&[(edge - P, 2 * P)], G, T, |tile| {
            assert_eq!(tile, G);
            C
        });
        assert_eq!(seen, [(C, T), (edge, P)]);
        let src = [(G - P, P), (edge, P)];
        assert_eq!(expand_reads_in(&src, G, T, |_| unreachable!()), src);
        assert_eq!(expand_reads_in(&src, 0, 0, |_| unreachable!()), src);
        assert!(expand_reads_in(&[(G, 0), (0, G + 1)], G, T, |_| unreachable!()).is_empty());
    }
    #[test]
    fn both_edges_remapped_duplicates_holes_and_saturating_end() {
        let aliases = [C + 2 * T, 0, C, C];
        let f = |tile| aliases[(tile - G) / T];
        let all = [(G - 1, 4 * T + 2)];
        let expected = [(C, T), (C + 2 * T, T), (G - P, P), (G + 4 * T, P)];
        assert_eq!(expand_reads_in(&all, G, 4 * T, f), expected);
        let overflow = expand_reads_in(&[(G, usize::MAX)], G, 4 * T, f);
        assert_eq!(&overflow[..2], &expected[..2]);
        assert_eq!(overflow[2].0, G + 4 * T);
        assert_eq!(overflow[2].0 + overflow[2].1, usize::MAX & !(P - 1));
    }
}

/// Compute the sorted, disjoint `(base, bytes)` cold consumer runs strictly inside single entries
/// of `ranges` (each within one OS `VirtualAlloc` allocation) that are NOT yet covered by
/// `scanned`. Returns empty when all consumer reads were already scanned by `take_hot`.
#[cfg(test)]
pub(super) fn cold_consumer_runs(
    reads: &[(usize, usize)],
    ranges: &[(usize, usize)],
    scanned: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    if reads.is_empty() || ranges.is_empty() {
        return Vec::new();
    }
    let mut coalesced = Vec::with_capacity(reads.len());
    for &(at, len) in reads {
        coalesce_sparse_read_into(&mut coalesced, at, len);
    }
    cold_runs_from_sorted(&coalesced, ranges, scanned)
}

// expand_view_reads already returns page-aligned disjoint intervals in order.
// Keep allocation boundaries even for adjacent ranges in separate VADs.
fn cold_runs_from_sorted(
    coalesced: &[(usize, usize)],
    ranges: &[(usize, usize)],
    scanned: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if ranges.is_empty() {
        return out;
    }
    for &(rbase, rlen) in coalesced {
        if rbase == 0 || rlen == 0 {
            continue;
        }
        let rlo = rbase;
        let rhi = rbase.saturating_add(rlen);
        let idx = ranges.partition_point(|&(b, n)| b.saturating_add(n) <= rlo);
        for &(rb, rn) in &ranges[idx..] {
            if rb >= rhi {
                break;
            }
            let lo = rlo.max(rb);
            let hi = rhi.min(rb.saturating_add(rn));
            if lo >= hi {
                continue;
            }
            visit_uncovered_spans(lo, hi, scanned, |glo, ghi| {
                if ghi > glo {
                    out.push((glo, ghi - glo));
                }
            });
        }
    }
    out
}

/// Merge newly scanned `extra` runs into sorted, disjoint `scanned_runs` so downstream texture
/// uploads (`upload_all_with_scanned`) know those spans were scanned & reset in this look.
pub(super) fn merge_scanned_runs(scanned: &mut Vec<(usize, usize)>, extra: &[(usize, usize)]) {
    if extra.is_empty() {
        return;
    }
    scanned.extend_from_slice(extra);
    sort_and_merge_runs(scanned);
}

fn sort_and_merge_runs(scanned: &mut Vec<(usize, usize)>) {
    scanned.sort_unstable_by_key(|&(b, _)| b);
    let mut write = 0usize;
    for read in 0..scanned.len() {
        let (b, n) = scanned[read];
        if n == 0 {
            continue;
        }
        if write > 0 {
            let (pb, pn) = scanned[write - 1];
            let pe = pb.saturating_add(pn);
            if b <= pe {
                let ne = pe.max(b.saturating_add(n));
                scanned[write - 1].1 = ne - pb;
                continue;
            }
        }
        scanned[write] = (b, n);
        write += 1;
    }
    scanned.truncate(write);
}

/// Return `(alloc_groups, total_bytes)` when `cold_runs` should fan out across `WatchPool`.
pub(super) fn should_parallelize_cold_consumer_runs(
    cold_runs: &[(usize, usize)],
    alloc_regions: &[(usize, usize)],
    threads: usize,
) -> Option<(Vec<std::ops::Range<usize>>, usize)> {
    if threads < 2 || cold_runs.len() < 2 {
        return None;
    }
    let covered: usize = cold_runs.iter().map(|r| r.1).sum();
    let alloc_groups = group_runs_by_alloc(cold_runs, alloc_regions);
    should_parallelize_runs(cold_runs, &alloc_groups, covered, threads)
        .then_some((alloc_groups, covered))
}

/// Scan any cold (uncovered by `take_hot`) sub-spans of submitted GPU consumer reads via
/// `GetWriteWatch` strictly before `sparse::before_execute_with_writes` runs.
///
/// Only pages that Windows' `MEM_WRITE_WATCH` actually recorded a CPU write to enter `dirty` and
/// re-activate in `HOT` (`keep_hot_at`): clean static buffers never pollute `HOT` and unobserved
/// GPU writes are never overwritten.
pub(super) unsafe fn scan_cold_consumer_reads(
    u: &crate::gpu::uma::Uma,
    reads: &[(usize, usize)],
    ranges: &Arc<Vec<(usize, usize)>>,
    buf: &mut [*mut c_void],
    dirty: &mut Vec<usize>,
    page: &mut u32,
    mut measurement: Option<&mut WatchMeasurement>,
    scanned_runs: &mut Vec<(usize, usize)>,
) -> (usize, usize) {
    if reads.is_empty() {
        return (0, 0);
    }
    let expanded = expand_view_reads(u, reads);
    let mut cold_runs = cold_runs_from_sorted(&expanded, ranges.as_slice(), scanned_runs);
    if cold_runs.is_empty() {
        return (0, 0);
    }
    if cold_runs.len() >= 2 {
        cold_runs.sort_unstable_by_key(|&(b, _)| b);
    }
    let covered: usize = cold_runs.iter().map(|r| r.1).sum();
    let count = cold_runs.len();
    let first = dirty.len();
    {
        let _looking = LookingGuard::enter();
        let threads = watch_parallel_threads();
        let ran_parallel = if threads >= 2 && count >= 2 {
            let alloc_regions = alloc_regions_snapshot();
            if let Some((alloc_groups, _)) =
                should_parallelize_cold_consumer_runs(&cold_runs, &alloc_regions, threads)
            {
                global_watch_pool(threads).is_some_and(|pool| {
                    pool.execute(
                        &cold_runs,
                        &alloc_groups,
                        ranges.as_slice(),
                        buf,
                        dirty,
                        page,
                        measurement.as_deref_mut(),
                        threads,
                    )
                })
            } else {
                false
            }
        } else {
            false
        };
        if !ran_parallel {
            take_runs_sequential(&cold_runs, ranges.as_slice(), buf, dirty, page, measurement);
        }
    }
    if dirty.len() > first {
        let now = std::time::Instant::now();
        let frame = super::super::present::frames();
        keep_hot_at(&dirty[first..], now, frame);
    }
    merge_scanned_runs(scanned_runs, &cold_runs);
    (covered, count)
}

pub(super) fn start_walk(ranges: &Arc<Vec<(usize, usize)>>) {
    {
        let mut g = WALK_RANGES.lock().unwrap();
        if !g.as_ref().is_some_and(|r| Arc::ptr_eq(r, ranges)) {
            *g = Some(Arc::clone(ranges));
        }
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("ucl-watch-walk".into()).spawn(|| unsafe { walk() });
        let keep = hot_for();
        crate::xlog_info!(
            "D3D12.X: a look for CPU writes takes the {} KiB blocks written in the last {} ms (1-shot) / {} frames (repeated, max {} ms, gap {} MiB); a thread walks the rest (UCL_WATCH_HOT=0: every look walks everything)",
            hot_block_bytes() >> 10,
            keep.as_millis(),
            hot_frames(),
            max_hot_for(keep).as_millis(),
            hot_gap() >> 20
        );
    });
}

/// Chunk size (8 MiB) for `ucl-watch-walk`'s `GetWriteWatch(0)` peeks so it yields to `LOOKING`
/// (`take_hot`) and `VirtualFree` promptly, reducing Windows per-process VAD-lock contention,
/// while fitting 100%-dirty 4 KiB pages into a 2048-slot buffer in one call.
pub(super) const WALK_STEP: usize = 8 << 20;
pub(super) const WALK_ACTIVE_PAUSE: std::time::Duration = std::time::Duration::from_millis(50);
pub(super) const WALK_IDLE_THRESHOLD_US: u64 = 5_000_000;
pub(super) const WALK_IDLE_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(50);

/// Whether `ucl-watch-walk` should run a scan pass now. Runs every active tick while submits are
/// recent (`<= 5 s` since `LAST_SUBMIT`, so low-FPS frames or frame spikes never back off); while
/// genuinely idle `> 5 s`, skips intermediate wakeups to reduce VM-lock contention yet still polls
/// every `50 ms` so newly written cold blocks never sit in a wide blind window.
pub(super) fn walk_should_run(
    last_submit_us: u64,
    now_us_val: u64,
    since_last_pass: std::time::Duration,
) -> bool {
    last_submit_us == 0
        || now_us_val.saturating_sub(last_submit_us) <= WALK_IDLE_THRESHOLD_US
        || since_last_pass >= WALK_IDLE_POLL_INTERVAL
}

/// The walk: all watched memory in steps of 8 MiB, without taking the written pages (they stay
/// reported until a look takes them); a block with a written page is hot from then on.
unsafe fn walk() {
    crate::hle::thread_priority::boost_xcl_frame_thread("ucl-watch-walk");
    let mut buf: Vec<*mut c_void> = vec![std::ptr::null_mut(); WALK_STEP >> 12];
    let mut found: Vec<usize> = Vec::new();
    let mut hot_scratch: Vec<usize> = Vec::new();
    let mut cold_scratch: Vec<(usize, usize)> = Vec::new();
    let mut last_pass = std::time::Instant::now()
        .checked_sub(WALK_IDLE_POLL_INTERVAL)
        .unwrap_or_else(std::time::Instant::now);
    loop {
        let ranges = WALK_RANGES.lock().unwrap().clone();
        let Some(ranges) = ranges else {
            std::thread::sleep(std::time::Duration::from_millis(5));
            continue;
        };
        if !walk_should_run(
            LAST_SUBMIT.load(Ordering::Relaxed),
            now_us(),
            last_pass.elapsed(),
        ) {
            std::thread::sleep(WALK_ACTIVE_PAUSE);
            continue;
        }
        // (`UCL_LOOK_STATS=2`: how long a pass takes – how long a write to a block no look takes
        // may wait to be found)
        let pass = super::super::write_watch_stats::deep().then(std::time::Instant::now);
        // Skip blocks that are already freshly hot (per-submit `take_hot` scans them directly)
        // while keeping 100% coverage of all cold blocks and blocks within `walk_hot_margin` of
        // cooling. When `keep < 500 ms`, `fresh_hot_blocks_into` returns `false` and we bypass
        // skipping to scan every watched range.
        let walk_now = std::time::Instant::now();
        let walk_frame = super::super::present::frames();
        let scan_ranges: &[(usize, usize)] =
            if fresh_hot_blocks_into_at(walk_now, walk_frame, &mut hot_scratch) && !hot_scratch.is_empty() {
                cold_walk_ranges_into(&ranges, &hot_scratch, &mut cold_scratch);
                &cold_scratch[..]
            } else {
                &ranges[..]
            };
        scan_walk_ranges_with_block(
            scan_ranges,
            WALK_STEP,
            hot_block_bytes(),
            &mut buf,
            &mut found,
            true,
            |blocks| {
                let now = std::time::Instant::now();
                let frame = super::super::present::frames();
                let mut g = HOT.lock().unwrap();
                let h = g.get_or_insert_with(HotBlocks::default);
                let promoted = promote_walk_blocks_at(h, blocks, now, frame);
                if promoted > 0 {
                    HOT_STATS[3].fetch_add(promoted, Ordering::Relaxed);
                    WALK_FOUND.fetch_max(now_us(), Ordering::Release);
                }
            },
        );
        last_pass = std::time::Instant::now();
        if let Some(pass) = pass {
            super::super::write_watch_stats::walk_pass(pass.elapsed());
        }
        // a pass takes the process's memory lock per 8 MiB chunk; the 50 ms pause keeps
        // background walking from contending with the title's own submits and allocations
        std::thread::sleep(WALK_ACTIVE_PAUSE);
    }
}

/// Peek `cold_ranges` in `step`-byte chunks using `GetWriteWatch(0)` (without resetting OS dirty
/// bits) and pass each step's written `HOT_BLOCK` (`256 KiB`) bases (covering every `block_size`
/// promotion group touched by a dirty page) to `on_found`.
pub(super) unsafe fn scan_walk_ranges_with_block(
    cold_ranges: &[(usize, usize)],
    step: usize,
    block_size: usize,
    buf: &mut [*mut c_void],
    found: &mut Vec<usize>,
    yield_while_looking: bool,
    mut on_found: impl FnMut(&[usize]),
) {
    debug_assert!(block_size >= HOT_BLOCK && block_size.is_power_of_two());
    let mask = !(block_size - 1);
    let bounded = bound_watch_pages();
    for &(base, size) in cold_ranges {
        let end = base.saturating_add(size);
        let mut at = base;
        while at < end {
            let stop = at.saturating_add(step).min(end);
            let mut from = at;
            while from < stop {
                if yield_while_looking {
                    while LOOKING.load(Ordering::Acquire) {
                        std::thread::yield_now();
                    }
                }
                let capacity = if bounded { watch_page_limit(from, stop, buf.len()) } else { buf.len() };
                if capacity == 0 {
                    break;
                }
                let (mut n, mut page) = (capacity, 0u32);
                if GetWriteWatch(0, from as *const c_void, stop - from, buf.as_mut_ptr(), &mut n, &mut page) != 0 || n == 0 {
                    break;
                }
                if crate::ram_telemetry::idle_dup::is_active() {
                    crate::ram_telemetry::idle_dup::note_cpu_write_ptrs(&buf[..n]);
                }
                let mut last_group = usize::MAX;
                for &p in &buf[..n] {
                    let group = p as usize & mask;
                    if group != last_group {
                        let mut b = group;
                        let g_end = group.saturating_add(block_size);
                        while b < g_end {
                            found.push(b);
                            match b.checked_add(HOT_BLOCK) {
                                Some(next) => b = next,
                                None => break,
                            }
                        }
                        last_group = group;
                    }
                }
                if n < capacity {
                    break;
                }
                // go on after the promotion block of the last page reported
                let Some(next) = (buf[n - 1] as usize & mask).checked_add(block_size) else {
                    break;
                };
                from = next;
            }
            if !found.is_empty() {
                on_found(found);
                found.clear();
            }
            at = stop;
        }
    }
}

/// Peek `cold_ranges` in `step`-byte chunks using `GetWriteWatch(0)` (without resetting OS dirty
/// bits) and pass each step's written `HOT_BLOCK` bases to `on_found`.
#[cfg(test)]
pub(super) unsafe fn scan_walk_ranges(
    cold_ranges: &[(usize, usize)],
    step: usize,
    buf: &mut [*mut c_void],
    found: &mut Vec<usize>,
    yield_while_looking: bool,
    on_found: impl FnMut(&[usize]),
) {
    scan_walk_ranges_with_block(cold_ranges, step, HOT_BLOCK, buf, found, yield_while_looking, on_found);
}

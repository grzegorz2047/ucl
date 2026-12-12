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
    keep_hot(&found, std::time::Instant::now());
    found.len()
}

/// The written pages of all hot blocks, in pieces (a submit's look waits for one at most).
unsafe fn take_round(buf: &mut [*mut c_void]) -> usize {
    const PIECE: usize = 64 << 20;
    // (frame before `began`: guarantees `began` is never earlier than `frame`'s start,
    // and both precede asking for ranges so memory new after that is not in the round)
    let frame = super::super::present::activity().0;
    let began = now_us();
    let Some((ranges, all)) = last_watch_ranges() else { return 0 };
    let mut n = 0;
    for (base, size) in hot_runs(&ranges, std::time::Instant::now()).0 {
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
            let mut buf: Vec<*mut c_void> = vec![std::ptr::null_mut(); 16384];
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

/// The written pages of the hot blocks inside `ranges` (see `hot_looks`).
/// Returns `(covered_bytes, run_count)` actually submitted to `GetWriteWatch`.
pub(super) unsafe fn take_hot(
    ranges: &Arc<Vec<(usize, usize)>>,
    buf: &mut [*mut c_void],
    dirty: &mut Vec<usize>,
    page: &mut u32,
    mut measurement: Option<&mut WatchMeasurement>,
) -> (usize, usize) {
    start_walk(ranges);
    let now = std::time::Instant::now();
    let (runs, hot_now) = hot_runs(ranges, now);
    let first = dirty.len();
    LOOKING.store(true, Ordering::Release);
    for &(base, size) in &runs {
        take_written_with_fallback(base, size, ranges.as_slice(), buf, dirty, page, measurement.as_deref_mut());
    }
    LOOKING.store(false, Ordering::Release);
    keep_hot(&dirty[first..], now);
    let n = HOT_STATS[0].fetch_add(1, Ordering::Relaxed) + 1;
    let r = HOT_STATS[1].fetch_add(runs.len() as u64, Ordering::Relaxed) + runs.len() as u64;
    let covered: usize = runs.iter().map(|r| r.1).sum();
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
    (covered, runs.len())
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
        crate::xlog_info!(
            "D3D12.X: a look for CPU writes takes the blocks written in the last {} ms; a thread walks the rest (UCL_WATCH_HOT=0: every look walks everything)",
            hot_for().as_millis()
        );
    });
}

/// The walk: all watched memory in steps of 64 MiB, without taking the written pages (they stay
/// reported until a look takes them); a block with a written page is hot from then on.
unsafe fn walk() {
    crate::hle::thread_priority::boost_xcl_frame_thread("ucl-watch-walk");
    const STEP: usize = 128 << 20;
    let mut buf: Vec<*mut c_void> = vec![std::ptr::null_mut(); 8192];
    let mut found: Vec<usize> = Vec::new();
    loop {
        let ranges = WALK_RANGES.lock().unwrap().clone();
        let Some(ranges) = ranges else {
            std::thread::sleep(std::time::Duration::from_millis(5));
            continue;
        };
        // (`UCL_LOOK_STATS=2`: how long a pass takes – how long a write to a block no look takes
        // may wait to be found)
        let pass = super::super::look_stats::deep().then(std::time::Instant::now);
        // Skip blocks that are already freshly hot (per-submit `take_hot` scans them directly)
        // while keeping 100% coverage of all cold blocks and blocks within `walk_hot_margin` of
        // cooling. When `keep < 500 ms`, `fresh_hot_blocks` returns `None` and we bypass skipping
        // to scan every watched range.
        let cold_owned;
        let scan_ranges: &[(usize, usize)] = match fresh_hot_blocks(std::time::Instant::now()) {
            Some(hot_fresh) if !hot_fresh.is_empty() => {
                cold_owned = cold_walk_ranges(&ranges, &hot_fresh);
                &cold_owned[..]
            }
            _ => &ranges[..],
        };
        scan_walk_ranges(scan_ranges, STEP, &mut buf, &mut found, true, |blocks| {
            let now = std::time::Instant::now();
            let mut g = HOT.lock().unwrap();
            let h = g.get_or_insert_with(HotBlocks::default);
            let promoted = promote_walk_blocks(h, blocks, now);
            if promoted > 0 {
                HOT_STATS[3].fetch_add(promoted, Ordering::Relaxed);
                WALK_FOUND.fetch_max(now_us(), Ordering::Release);
            }
        });
        if let Some(pass) = pass {
            super::super::look_stats::walk_pass(pass.elapsed());
        }
        // a pass takes the process's memory lock some hundred times (a call each); the pause keeps
        // the thread from holding up the title's own calls
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
}

/// Peek `cold_ranges` in `step`-byte chunks using `GetWriteWatch(0)` (without resetting OS dirty
/// bits) and pass each step's written 2 MiB block bases to `on_found`.
pub(super) unsafe fn scan_walk_ranges(
    cold_ranges: &[(usize, usize)],
    step: usize,
    buf: &mut [*mut c_void],
    found: &mut Vec<usize>,
    yield_while_looking: bool,
    mut on_found: impl FnMut(&[usize]),
) {
    for &(base, size) in cold_ranges {
        let end = base.saturating_add(size);
        let mut at = base;
        while at < end {
            let stop = at.saturating_add(step).min(end);
            let mut from = at;
            if yield_while_looking {
                while LOOKING.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
            }
            while from < stop {
                let (mut n, mut page) = (buf.len(), 0u32);
                if GetWriteWatch(0, from as *const c_void, stop - from, buf.as_mut_ptr(), &mut n, &mut page) != 0 || n == 0 {
                    break;
                }
                let mut last = usize::MAX;
                for &p in &buf[..n] {
                    let b = p as usize & !(HOT_BLOCK - 1);
                    if b != last {
                        found.push(b);
                        last = b;
                    }
                }
                if n < buf.len() {
                    break;
                }
                // go on after the block of the last page reported
                let Some(next) = (buf[n - 1] as usize & !(HOT_BLOCK - 1)).checked_add(HOT_BLOCK) else {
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

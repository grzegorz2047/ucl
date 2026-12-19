//! A few worker threads that share one submit's bulk memory work: the scan of written pages and
//! the copies into the staging ring (`sparse::before_execute`). The submitting thread takes part
//! and waits for the workers, so nothing of the submit is left running when `run` returns.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, TryLockError};
use std::time::{Duration, Instant};

/// What one `run` shares: the function and how many calls it makes (one per item).
struct Job {
    /// the caller's closure: valid while `run` waits for every worker that took the job
    f: *const (dyn Fn(usize) + Sync),
    items: usize,
    /// when it was handed out
    start: Instant,
}

/// How a `run`'s items were shared (`UCL_LOOK_STATS=2` reports it for the scan): a caller that
/// did most of them itself, or workers that came late, make the pool worth nothing.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Shares {
    pub by_caller: usize,
    pub by_workers: usize,
    /// how long after the job was handed out the first worker took an item (None: none did)
    pub first: Option<Duration>,
}

// SAFETY: the pointer is only used while `run` (which holds the closure) waits.
unsafe impl Send for Job {}

struct State {
    gen: u64,
    job: Option<Job>,
    /// workers that took the job and have not finished it
    running: usize,
}

struct Shared {
    state: Mutex<State>,
    published_gen: AtomicU64,
    start: Condvar,
    done: Condvar,
    next: AtomicUsize,
    /// the job's items the workers did, and the ns until the first of them took one (`Shares`)
    by_workers: AtomicUsize,
    first_ns: AtomicU64,
    /// an item of the job panicked on a worker: `run` panics on the caller's thread once all are
    /// back, as the item would have there (its work was not done: nothing may go on as if it was)
    panicked: AtomicBool,
}

struct Pool {
    shared: Arc<Shared>,
}

// The shared workers help one caller at a time.
static ONE: Mutex<()> = Mutex::new(());

const MAX_COPY_POOL_SPIN_US: u64 = 2_000;

fn parse_copy_pool_spin_us(raw: Option<&str>) -> u64 {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0;
    };
    match s.parse::<u64>() {
        Ok(us) => us.min(MAX_COPY_POOL_SPIN_US),
        Err(_) => 0,
    }
}

fn copy_pool_spin_duration() -> Duration {
    static DUR: OnceLock<Duration> = OnceLock::new();
    *DUR.get_or_init(|| {
        let raw = std::env::var("UCL_COPY_POOL_SPIN_US").ok();
        Duration::from_micros(parse_copy_pool_spin_us(raw.as_deref()))
    })
}

fn worker(s: Arc<Shared>) {
    crate::hle::thread_priority::boost_xcl_frame_thread("ucl-copy");
    let spin_dur = copy_pool_spin_duration();
    let mut seen = 0u64;
    loop {
        if !spin_dur.is_zero() && seen > 0 && s.published_gen.load(Ordering::Acquire) == seen {
            let spin_start = Instant::now();
            while s.published_gen.load(Ordering::Acquire) == seen {
                if spin_start.elapsed() >= spin_dur {
                    break;
                }
                std::hint::spin_loop();
            }
        }
        let (f, items, start) = {
            let mut st = s.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.gen == seen || st.job.is_none() {
                st = s.start.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            seen = st.gen;
            st.running += 1;
            let j = st.job.as_ref().expect("job");
            (j.f, j.items, j.start)
        };
        let mut did = 0usize;
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
            let i = s.next.fetch_add(1, Ordering::Relaxed);
            if i >= items {
                break;
            }
            if did == 0 {
                s.first_ns.fetch_min(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            did += 1;
            // SAFETY: `run` waits for `running` to reach 0 before its closure goes away
            unsafe { (*f)(i) };
        }));
        // (before `running` goes down: `run` reads it once that is 0)
        if ran.is_err() {
            s.panicked.store(true, Ordering::Relaxed);
        }
        s.by_workers.fetch_add(did, Ordering::Relaxed);
        let mut st = s.state.lock().unwrap_or_else(|e| e.into_inner());
        st.running -= 1;
        if st.running == 0 {
            s.done.notify_all();
        }
    }
}

fn default_copy_threads_for(wine: bool, cores: usize) -> usize {
    if wine {
        2
    } else {
        (cores / 2).clamp(4, 6).min(cores.saturating_sub(1).max(1))
    }
}

fn default_copy_threads(wine: bool) -> usize {
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    default_copy_threads_for(wine, cores)
}

/// `UCL_COPY_THREADS` workers (4–6 on multi-core native Windows / 2 under Wine unless given, 0:
/// none), started with the first use.
fn pool() -> Option<&'static Pool> {
    static POOL: OnceLock<Option<Pool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let n: usize = std::env::var("UCL_COPY_THREADS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(|| default_copy_threads(crate::util::under_wine()))
            .min(15);
        if n == 0 {
            return None;
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(State { gen: 0, job: None, running: 0 }),
            published_gen: AtomicU64::new(0),
            start: Condvar::new(),
            done: Condvar::new(),
            next: AtomicUsize::new(0),
            by_workers: AtomicUsize::new(0),
            first_ns: AtomicU64::new(u64::MAX),
            panicked: AtomicBool::new(false),
        });
        let mut made = 0;
        for i in 0..n {
            let s = Arc::clone(&shared);
            if std::thread::Builder::new().name(format!("ucl-copy-{i}")).spawn(move || worker(s)).is_ok() {
                made += 1;
            }
        }
        (made > 0).then_some(Pool { shared })
    })
    .as_ref()
}

/// `f(0) … f(items - 1)`, on the calling thread and the workers; returns when all have returned,
/// with who did them.
pub(super) fn run(items: usize, f: &(dyn Fn(usize) + Sync)) -> Shares {
    let Some(p) = (items > 1).then(pool).flatten() else {
        (0..items).for_each(f);
        return Shares { by_caller: items, ..Shares::default() };
    };
    // A busy pool must not keep another submitting thread from sending its own work to the GPU.
    let _one = match ONE.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(err)) => err.into_inner(),
        Err(TryLockError::WouldBlock) => {
            (0..items).for_each(f);
            return Shares { by_caller: items, ..Shares::default() };
        }
    };
    // SAFETY: the pointer outlives the workers' use of it (`run` waits for them below)
    let erased: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(f) };
    {
        let mut st = p.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        p.shared.next.store(0, Ordering::Relaxed);
        p.shared.by_workers.store(0, Ordering::Relaxed);
        p.shared.first_ns.store(u64::MAX, Ordering::Relaxed);
        p.shared.panicked.store(false, Ordering::Relaxed);
        st.gen += 1;
        st.job = Some(Job { f: erased, items, start: Instant::now() });
        p.shared.published_gen.store(st.gen, Ordering::Release);
    }
    p.shared.start.notify_all();
    let mut by_caller = 0;
    // (a panic of the caller's own item waits for the workers too: they still use `f`)
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
        let i = p.shared.next.fetch_add(1, Ordering::Relaxed);
        if i >= items {
            break;
        }
        f(i);
        by_caller += 1;
    }));
    if ran.is_err() {
        // (the items no one took yet are not started)
        p.shared.next.store(items, Ordering::Relaxed);
    }
    let mut st = p.shared.state.lock().unwrap_or_else(|e| e.into_inner());
    while st.running > 0 {
        st = p.shared.done.wait(st).unwrap_or_else(|e| e.into_inner());
    }
    st.job = None;
    drop(st);
    if let Err(panic) = ran {
        std::panic::resume_unwind(panic);
    }
    if p.shared.panicked.load(Ordering::Relaxed) {
        panic!("worker_pool: an item panicked on a worker thread");
    }
    let first = p.shared.first_ns.load(Ordering::Relaxed);
    Shares { by_caller, by_workers: p.shared.by_workers.load(Ordering::Relaxed), first: (first != u64::MAX).then(|| Duration::from_nanos(first)) }
}

#[cfg(test)]
mod tests;

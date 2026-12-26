//! Bounded preparation of file-backed zlib and BCPack requests, with per-worker scratch
//! reuse and bounded head-of-line (HoL) bypass for small non-overlapping direct reads.
//! The queue thread owns file/memory reads, cancellation checks, and FIFO retirement;
//! decoders own private buffers and run at `THREAD_PRIORITY_BELOW_NORMAL`.

use super::{
    bcpack_unpack_into, cpu_range, deliver_physical_pages, execute_with_scratch, in_sparse_memory,
    note_request, read_exact_at, read_memory_source, with_pages_here, write_pages_here, writable, Entry, FileInner, QueueInner,
    Request, E_ABORT, E_ACCESS_VIOLATION, E_FILE_HANDLE, E_ZLIB_DATA,
};
use crate::util::{HRESULT, S_OK};
use std::collections::{HashMap, VecDeque};
#[cfg(test)]
use std::sync::atomic::{AtomicI32, AtomicUsize};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};
use windows_sys::Win32::Foundation::E_OUTOFMEMORY;

/// Maximum retained capacity per per-worker decompression scratch buffer (4 MiB).
/// Spike allocations above this cap shrink back down after the request finishes so 16 GiB hosts
/// do not pin transient peaks permanently.
pub(super) const MAX_RETAINED_SCRATCH_BYTES: usize = 4 * 1024 * 1024;

/// Maximum consecutive small uncompressed/direct reads allowed to bypass an in-flight heavy
/// `BCPack` chunk before forcing a FIFO drain.
pub(super) const MAX_HOL_BYPASS: usize = 4;

/// Maximum payload size of a small uncompressed/direct read eligible for bounded HoL bypass.
pub(super) const MAX_HOL_BYPASS_BYTES: usize = 64 * 1024;

/// Parse `UCL_DSTORAGE_PARALLEL_BCPACK`: enabled by default; `"0"`/`"false"`/`"off"` disables
/// parallel BCPack worker dispatch and bounded HoL bypass cleanly for bisection.
pub(super) fn parse_parallel_bcpack_env(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim),
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off")
    )
}

pub(super) fn parallel_bcpack_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = parse_parallel_bcpack_env(std::env::var("UCL_DSTORAGE_PARALLEL_BCPACK").ok().as_deref());
        if !enabled {
            crate::xlog_info!("DirectStorage: parallel BCPack and HoL bypass disabled (UCL_DSTORAGE_PARALLEL_BCPACK=0)");
        }
        enabled
    })
}

pub(super) fn parallel_zlib_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_parallel_enabled_for(
            std::env::var("UCL_DSTORAGE_PARALLEL_DECOMPRESS").ok().as_deref(),
            crate::util::under_wine(),
        )
    })
}

/// Per-worker reusable decompression scratch buffers with a bounded high-water trim cap.
#[derive(Default)]
pub(super) struct WorkerScratch {
    /// Intermediate stage-1 buffer for zlib / two-stage `zlib -> BCPack`.
    pub(super) stage1: Vec<u8>,
    /// Intermediate rANS lane-record buffer for `bcpack::decode_into`.
    pub(super) bcpack_records: Vec<u8>,
    /// Output buffer for sequential BCPack requests when not using `StagingBuffer`.
    pub(super) output: Vec<u8>,
}

impl WorkerScratch {
    pub(super) fn prepare_zeroed(buf: &mut Vec<u8>, len: usize) {
        buf.clear();
        buf.resize(len, 0);
    }

    pub(super) fn trim_to(&mut self, cap: usize) {
        Self::trim_vec(&mut self.stage1, cap);
        Self::trim_vec(&mut self.bcpack_records, cap);
        Self::trim_vec(&mut self.output, cap);
    }

    fn trim_vec(buf: &mut Vec<u8>, cap: usize) {
        buf.clear();
        if buf.capacity() > cap {
            buf.shrink_to(cap);
        }
    }
}

/// Decode a zlib stream into a caller-provided contiguous buffer with no output growth.
/// Miniz validates the zlib checksum and uses an inline DecompressorOxide as its codec state.
/// When `exact` is true, the decoded byte count must match `output.len()`.
pub(super) fn decompress_zlib_slice(compressed: &[u8], output: &mut [u8], exact: bool) -> Result<usize, HRESULT> {
    match miniz_oxide::inflate::decompress_slice_iter_to_slice(output, std::iter::once(compressed), true, false) {
        Ok(written) if !exact || written == output.len() => Ok(written),
        _ => Err(E_ZLIB_DATA),
    }
}

const CODEC_STATE_BYTES: usize = std::mem::size_of::<miniz_oxide::inflate::core::DecompressorOxide>();

struct StagingBudget {
    max: usize,
    used: Mutex<usize>,
    capacity: Condvar,
    #[cfg(test)]
    metrics: TestCounters,
}

impl StagingBudget {
    fn try_reserve(self: &Arc<Self>, bytes: usize) -> Option<Reservation> {
        let mut used = self.used.lock().unwrap();
        if bytes > self.max - *used {
            return None;
        }
        *used += bytes;
        Some(Reservation { budget: Arc::clone(self), bytes })
    }

    fn wait_for_capacity(&self, bytes: usize, closed: &AtomicBool) {
        let used = self.used.lock().unwrap();
        drop(self.capacity.wait_while(used, |used| bytes > self.max - *used && !closed.load(Ordering::Acquire)).unwrap());
    }

    fn wake_waiters(&self) {
        let _used = self.used.lock().unwrap();
        self.capacity.notify_all();
    }
}

/// Reserved bytes travel with their owners through the decode queue and FIFO retirement.
struct Reservation {
    budget: Arc<StagingBudget>,
    bytes: usize,
}

impl Reservation {
    fn split(&mut self, bytes: usize) -> Self {
        self.bytes -= bytes;
        Self { budget: Arc::clone(&self.budget), bytes }
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut used = self.budget.used.lock().unwrap();
        *used -= self.bytes;
        self.budget.capacity.notify_all();
    }
}

struct StagingBuffer {
    bytes: Box<[u8]>,
    // Drop the box before releasing its charge to other queues.
    _allocation: Reservation,
}

#[cfg(test)]
impl Drop for StagingBuffer {
    fn drop(&mut self) {
        self._allocation.budget.metrics.staged.fetch_sub(self.bytes.len(), Ordering::Relaxed);
    }
}

impl StagingBuffer {
    fn new(reservation: Reservation) -> Result<Self, HRESULT> {
        let len = reservation.bytes;
        let bytes = if len == 0 {
            Box::default()
        } else {
            let layout = std::alloc::Layout::array::<u8>(len).map_err(|_| E_OUTOFMEMORY)?;
            // SAFETY: global allocator and the u8 slice's box use the same nonempty
            // layout. alloc_zeroed initializes every byte, and ownership moves to Box.
            let raw = unsafe { std::alloc::alloc_zeroed(layout) };
            if raw.is_null() {
                return Err(E_OUTOFMEMORY);
            }
            unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(raw, len)) }
        };
        #[cfg(test)]
        {
            let metrics = &reservation.budget.metrics;
            let staged = metrics.staged.fetch_add(len, Ordering::Relaxed) + len;
            metrics.peak_staged.fetch_max(staged, Ordering::Relaxed);
        }
        Ok(Self { bytes, _allocation: reservation })
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TestEvent {
    BeforeDecode(u64),
    Prepared(u64),
    BeforeRetire(u64),
    Retired(u64),
    Bypassed(u64),
    BudgetWait,
}

#[cfg(test)]
pub(super) type TestHook = Arc<dyn Fn(TestEvent) + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeKind {
    /// Single-stage zlib (`bcpack == 0`): inflate exact `target_size` bytes into `output[..target_size]`.
    Zlib { target_size: usize },
    /// Single-stage BCPack (`!zlib && bcpack != 0`): unpack directly into `output[..n]`.
    Bcpack { mode: u8 },
    /// Two-stage `zlib -> BCPack`: inflate into `scratch.stage1[..stage1_limit]` (exact iff
    /// `exact_stage1`), then unpack into `output[..n]`.
    ZlibThenBcpack { mode: u8, stage1_limit: usize, exact_stage1: bool },
}

impl DecodeKind {
    #[cfg(test)]
    fn is_bcpack(self) -> bool {
        matches!(self, Self::Bcpack { .. } | Self::ZlibThenBcpack { .. })
    }

    fn codec_state_bytes(self) -> usize {
        match self {
            Self::Zlib { .. } | Self::ZlibThenBcpack { .. } => CODEC_STATE_BYTES,
            Self::Bcpack { .. } => 0,
        }
    }

    fn output_bytes(self, destination_size: usize) -> usize {
        match self {
            Self::Zlib { target_size } => target_size.max(destination_size),
            Self::Bcpack { .. } | Self::ZlibThenBcpack { .. } => destination_size,
        }
    }

    /// Estimate transient per-worker decode scratch (`bcpack_records` ~2x output plus `stage1`
    /// inflate buffer for two-stage `zlib -> BCPack`) charged against `StagingBudget` while a
    /// worker decodes the task.
    fn scratch_bytes(self, output_bytes: usize) -> usize {
        match self {
            Self::Zlib { .. } => 0,
            Self::Bcpack { .. } => output_bytes.saturating_mul(2),
            Self::ZlibThenBcpack { stage1_limit, .. } => {
                output_bytes.saturating_mul(2).saturating_add(stage1_limit)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TaskCharge {
    total: usize,
    scratch: usize,
}

fn decode_task(
    compressed: &[u8],
    output: &mut [u8],
    kind: DecodeKind,
    scratch: &mut WorkerScratch,
) -> Result<(), HRESULT> {
    match kind {
        DecodeKind::Zlib { target_size } => {
            decompress_zlib_slice(compressed, &mut output[..target_size], true)?;
            Ok(())
        }
        DecodeKind::Bcpack { mode } => {
            bcpack_unpack_into(mode, compressed, output, &mut scratch.bcpack_records)
        }
        DecodeKind::ZlibThenBcpack { mode, stage1_limit, exact_stage1 } => {
            WorkerScratch::prepare_zeroed(&mut scratch.stage1, stage1_limit);
            let written = decompress_zlib_slice(compressed, &mut scratch.stage1, exact_stage1)?;
            bcpack_unpack_into(mode, &scratch.stage1[..written], output, &mut scratch.bcpack_records)
        }
    }
}

struct DecompressTask {
    seq: u64,
    compressed: StagingBuffer,
    output: Reservation,
    codec_state: Reservation,
    scratch_charge: Reservation,
    kind: DecodeKind,
    tx: mpsc::Sender<DecompressResult>,
    #[cfg(test)]
    hook: Option<TestHook>,
}

struct DecompressResult {
    seq: u64,
    result: Result<StagingBuffer, HRESULT>,
}

struct PoolQueue {
    tasks: VecDeque<DecompressTask>,
    shutdown: bool,
}

struct SharedPool {
    queue: Mutex<PoolQueue>,
    work_available: Condvar,
    budget: Arc<StagingBudget>,
}

pub(super) struct DecompressPool {
    shared: Arc<SharedPool>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl DecompressPool {
    fn new(workers: usize, budget_bytes: usize) -> Option<Arc<Self>> {
        if workers == 0 {
            return None;
        }
        let mut pool = Self {
            shared: Arc::new(SharedPool {
                queue: Mutex::new(PoolQueue { tasks: VecDeque::new(), shutdown: false }),
                work_available: Condvar::new(),
                budget: Arc::new(StagingBudget {
                    max: budget_bytes,
                    used: Mutex::new(0),
                    capacity: Condvar::new(),
                    #[cfg(test)]
                    metrics: TestCounters::default(),
                }),
            }),
            workers: Vec::with_capacity(workers),
        };
        for id in 0..workers {
            let shared = Arc::clone(&pool.shared);
            match std::thread::Builder::new().name(format!("ucl-ds-decomp-{id}")).spawn(move || Self::worker_loop(shared)) {
                Ok(worker) => pool.workers.push(worker),
                Err(err) => {
                    crate::xlog_warn!("DirectStorage: could not start decompression workers ({err}); using sequential requests");
                    return None;
                }
            }
        }
        Some(Arc::new(pool))
    }

    fn worker_loop(shared: Arc<SharedPool>) {
        // Keep background decompression below normal priority so streaming bursts never
        // preempt title render/submit or audio threads.
        unsafe {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
            };
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
        #[cfg(test)]
        {
            let prio = unsafe {
                windows_sys::Win32::System::Threading::GetThreadPriority(
                    windows_sys::Win32::System::Threading::GetCurrentThread(),
                )
            };
            shared.budget.metrics.worker_priority.store(prio, Ordering::Relaxed);
        }
        let mut scratch = WorkerScratch::default();
        loop {
            let task = {
                let queue = shared.queue.lock().unwrap();
                let mut queue = shared.work_available.wait_while(queue, |q| q.tasks.is_empty() && !q.shutdown).unwrap();
                let Some(task) = queue.tasks.pop_front() else { break };
                task
            };
            #[cfg(test)]
            let counters = &shared.budget.metrics;
            let DecompressTask { seq, compressed, output, codec_state, scratch_charge, kind, tx, #[cfg(test)] hook } = task;
            // A worker owns each reservation until the associated allocation goes away.
            // Convert a panicking task into a completion so its queue cannot wait forever.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let compressed = compressed;
                let _codec_state = codec_state;
                #[cfg(test)]
                if let Some(hook) = hook {
                    hook(TestEvent::BeforeDecode(seq));
                }
                let mut output = StagingBuffer::new(output)?;
                #[cfg(test)]
                {
                    counters.started.fetch_add(1, Ordering::Relaxed);
                    if kind.is_bcpack() && scratch.bcpack_records.capacity() > 0 {
                        counters.scratch_reuses.fetch_add(1, Ordering::Relaxed);
                    }
                }
                let result = decode_task(&compressed.bytes, &mut output.bytes, kind, &mut scratch);
                #[cfg(test)]
                {
                    counters.completed.fetch_add(1, Ordering::Relaxed);
                    if kind.is_bcpack() {
                        counters.bcpack_jobs.fetch_add(1, Ordering::Relaxed);
                    }
                }
                result?;
                Ok(output)
            }))
            .unwrap_or(Err(E_ABORT));
            scratch.trim_to(MAX_RETAINED_SCRATCH_BYTES);
            drop(scratch_charge);
            let _ = tx.send(DecompressResult { seq, result });
        }
    }

    fn dispatch(&self, task: DecompressTask) {
        let mut queue = self.shared.queue.lock().unwrap();
        queue.tasks.push_back(task);
        self.shared.work_available.notify_one();
    }

    #[cfg(test)]
    fn metrics(&self) -> TestMetrics {
        let budget = &self.shared.budget;
        let counters = &budget.metrics;
        TestMetrics {
            budget_bytes: budget.max,
            current_staging_bytes: counters.staged.load(Ordering::Relaxed),
            peak_staging_bytes: counters.peak_staged.load(Ordering::Relaxed),
            jobs_started: counters.started.load(Ordering::Relaxed),
            jobs_completed: counters.completed.load(Ordering::Relaxed),
            bcpack_jobs: counters.bcpack_jobs.load(Ordering::Relaxed),
            scratch_reuses: counters.scratch_reuses.load(Ordering::Relaxed),
            worker_priority: counters.worker_priority.load(Ordering::Relaxed),
            budget_waits: counters.budget_waits.load(Ordering::Relaxed),
        }
    }
}

impl Drop for DecompressPool {
    fn drop(&mut self) {
        self.shared.queue.lock().unwrap().shutdown = true;
        self.shared.work_available.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

// The process owns the global pool after its first use. A scoped owner, such as
// an isolated test pool, shuts down and joins its workers on the last drop.
static DECOMPRESS_POOL: OnceLock<Option<Arc<DecompressPool>>> = OnceLock::new();

/// Minimum available physical RAM (`128 MiB`) required to dispatch DirectStorage decompression onto
/// the parallel staging pool; the staging budget itself is strictly capped (`32 MiB` on 16 GiB
/// hosts), so only acute physical-RAM exhaustion falls back inline.
pub(super) const PARALLEL_MIN_AVAIL_PHYS: u64 = 128 << 20;

/// Parse `UCL_DSTORAGE_PARALLEL_DECOMPRESS`: enabled by default on native Windows, disabled by
/// default under Wine/PS5 (where dmem/commit is tighter and `GlobalMemoryStatusEx` headroom is
/// unproven) unless explicitly opted in via `"1"` / `"true"` / `"on"`.
pub(super) fn parse_parallel_enabled_for(val: Option<&str>, under_wine: bool) -> bool {
    match val.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => true,
        _ => !under_wine,
    }
}

#[cfg(test)]
pub(super) fn parse_parallel_enabled(val: Option<&str>) -> bool {
    parse_parallel_enabled_for(val, false)
}

/// Pure headroom predicate: parallel staging requires at least `128 MiB` available physical RAM.
pub(super) fn parallel_ram_headroom_ok(avail_phys: Option<u64>) -> bool {
    avail_phys.is_none_or(|p| p >= PARALLEL_MIN_AVAIL_PHYS)
}

/// Choose default `(workers, staging_budget_mib)` scaled to total host RAM and logical CPUs so
/// 16 GiB hosts get bounded parallel zlib throughput without commit spikes while larger hosts
/// scale smoothly.
pub(super) fn default_pool_sizing(total_ram_gib: u64, logical_cpus: usize) -> (usize, usize) {
    let half_cores = (logical_cpus / 2).max(1);
    let (worker_cap, budget_mib) = if total_ram_gib <= 8 {
        (2, 16)
    } else if total_ram_gib <= 16 {
        (4, 32)
    } else if total_ram_gib <= 24 {
        (6, 48)
    } else {
        (8, 64)
    };
    let workers = half_cores.min(worker_cap).max(1);
    (workers, budget_mib)
}

fn host_memory_status() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.ullTotalPhys > 0)
        .then_some((m.ullTotalPhys, m.ullAvailPhys))
}

fn host_total_ram_gib() -> u64 {
    host_memory_status().map_or(16, |(total, _)| total.div_ceil(1 << 30))
}

/// Lock-free TTL (`250 ms`) caching `GlobalMemoryStatusEx` headroom checks so the DirectStorage
/// queue hot path does not make a syscall on every request.
const HEADROOM_CACHE_TTL_MS: u64 = 250;

fn headroom_clock_ms() -> u64 {
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    // Never 0 so 0 remains the uninitialized sentinel for `CACHED_AVAIL_PHYS_AT_MS`.
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

static CACHED_AVAIL_PHYS_BYTES: AtomicU64 = AtomicU64::new(u64::MAX);
static CACHED_AVAIL_PHYS_AT_MS: AtomicU64 = AtomicU64::new(0);

fn cached_avail_phys_with(
    now_ms: u64,
    at_slot: &AtomicU64,
    val_slot: &AtomicU64,
    query: impl FnOnce() -> Option<u64>,
) -> Option<u64> {
    let prev_ms = at_slot.load(Ordering::Acquire);
    if prev_ms != 0 && now_ms.saturating_sub(prev_ms) < HEADROOM_CACHE_TTL_MS {
        let raw = val_slot.load(Ordering::Relaxed);
        return (raw != u64::MAX).then_some(raw);
    }
    let fresh = query();
    val_slot.store(fresh.unwrap_or(u64::MAX), Ordering::Relaxed);
    at_slot.store(now_ms, Ordering::Release);
    fresh
}

fn live_parallel_headroom_ok() -> bool {
    if cfg!(test) {
        return true;
    }
    let avail = cached_avail_phys_with(
        headroom_clock_ms(),
        &CACHED_AVAIL_PHYS_AT_MS,
        &CACHED_AVAIL_PHYS_BYTES,
        || host_memory_status().map(|(_, avail)| avail),
    );
    parallel_ram_headroom_ok(avail)
}

pub(super) fn pool_for(queue: &QueueInner) -> Option<Arc<DecompressPool>> {
    #[cfg(test)]
    if let Some(pool) = queue.pool_override.get() {
        return pool.clone();
    }
    let want_bcpack = queue.parallel_bcpack_enabled();
    let want_zlib = !queue.source_memory && parallel_zlib_enabled();
    if !want_bcpack && !want_zlib {
        return None;
    }
    DECOMPRESS_POOL
        .get_or_init(|| {
            let ram_gib = host_total_ram_gib();
            let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
            let (default_workers, default_budget_mib) = default_pool_sizing(ram_gib, cpus);
            let workers = std::env::var("UCL_DSTORAGE_WORKERS")
                .ok()
                .and_then(|value| value.trim().parse().ok())
                .unwrap_or(default_workers)
                .clamp(1, 16);
            let budget_mib = std::env::var("UCL_DSTORAGE_MEMORY_BUDGET_MIB")
                .ok()
                .and_then(|value| value.trim().parse().ok())
                .unwrap_or(default_budget_mib)
                .clamp(1, 1024);
            crate::xlog_info!(
                "DirectStorage: parallel decompression pool started ({workers} below-normal workers, {budget_mib} MiB staging budget; host {ram_gib} GiB RAM, {cpus} logical CPUs)"
            );
            DecompressPool::new(workers, budget_mib * 1024 * 1024)
        })
        .clone()
}

pub(super) fn wake_waiters(_queue: &QueueInner) {
    #[cfg(test)]
    let pool = _queue.pool_override.get().or_else(|| DECOMPRESS_POOL.get());
    #[cfg(not(test))]
    let pool = DECOMPRESS_POOL.get();
    if let Some(Some(pool)) = pool {
        pool.shared.budget.wake_waiters();
    }
}

#[cfg(test)]
struct TestCounters {
    staged: AtomicUsize,
    peak_staged: AtomicUsize,
    started: AtomicUsize,
    completed: AtomicUsize,
    bcpack_jobs: AtomicUsize,
    scratch_reuses: AtomicUsize,
    worker_priority: AtomicI32,
    budget_waits: AtomicUsize,
}

#[cfg(test)]
impl Default for TestCounters {
    fn default() -> Self {
        Self {
            staged: AtomicUsize::new(0),
            peak_staged: AtomicUsize::new(0),
            started: AtomicUsize::new(0),
            completed: AtomicUsize::new(0),
            bcpack_jobs: AtomicUsize::new(0),
            scratch_reuses: AtomicUsize::new(0),
            // Sentinel so `worker_priority == THREAD_PRIORITY_BELOW_NORMAL (-1)` proves a worker ran.
            worker_priority: AtomicI32::new(i32::MIN),
            budget_waits: AtomicUsize::new(0),
        }
    }
}

#[cfg(test)]
struct TestMetrics {
    budget_bytes: usize,
    current_staging_bytes: usize,
    peak_staging_bytes: usize,
    jobs_started: usize,
    jobs_completed: usize,
    bcpack_jobs: usize,
    scratch_reuses: usize,
    worker_priority: i32,
    budget_waits: usize,
}

/// Half-open byte range overlap check `[a_start, a_start + a_len)` vs `[b_start, b_start + b_len)`.
/// Zero-length ranges never overlap.
#[inline]
fn ranges_overlap(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_start < b_end && b_start < a_end
}

/// Conservative overlap check between two virtual ranges (checking both raw addresses and
/// resolved `cpu_range` addresses so GPU-view aliases are never missed).
fn virtual_ranges_may_overlap(a_addr: u64, a_len: usize, b_addr: u64, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    if ranges_overlap(a_addr, a_len as u64, b_addr, b_len as u64) {
        return true;
    }
    let (Some(a_cpu), Some(b_cpu)) = (cpu_range(a_addr as usize, a_len), cpu_range(b_addr as usize, b_len)) else {
        return true;
    };
    ranges_overlap(a_cpu as u64, a_len as u64, b_cpu as u64, b_len as u64)
}

/// Whether candidate request `cand` conflicts in memory with an in-flight request `flight`
/// (WAW on destinations, or RAW when `cand` reads memory written by `flight`).
pub(super) fn requests_may_conflict(cand: &Request, flight: &Request) -> bool {
    if cand.dest_physical_pages() || flight.dest_physical_pages() {
        return true;
    }
    if virtual_ranges_may_overlap(
        cand.destination,
        cand.destination_size as usize,
        flight.destination,
        flight.destination_size as usize,
    ) {
        return true;
    }
    if cand.memory_source() {
        if cand.source_physical_pages() {
            return true;
        }
        if virtual_ranges_may_overlap(
            cand.source,
            cand.source_size as usize,
            flight.destination,
            flight.destination_size as usize,
        ) {
            return true;
        }
    }
    false
}

/// Whether a request qualifies as a small uncompressed/direct read for bounded HoL bypass.
fn is_hol_bypass_candidate(req: &Request) -> bool {
    !req.zlib()
        && req.bcpack() == 0
        && req.swizzle() == 0
        && !req.dest_physical_pages()
        && (req.destination_size as usize) <= MAX_HOL_BYPASS_BYTES
}

struct InFlightTask {
    seq: u64,
    req: Request,
    file: Option<Arc<FileInner>>,
    dest_pages: Option<Vec<usize>>,
    dest_on_stack: bool,
}

struct Pipeline<'a> {
    queue: &'a QueueInner,
    pool: Arc<DecompressPool>,
    tx: mpsc::Sender<DecompressResult>,
    rx: mpsc::Receiver<DecompressResult>,
    in_flight: VecDeque<InFlightTask>,
    completed: HashMap<u64, Result<StagingBuffer, HRESULT>>,
    outstanding_workers: usize,
    parallel_zlib: bool,
    parallel_bcpack: bool,
    hol_bypasses: usize,
}

impl<'a> Pipeline<'a> {
    fn new(queue: &'a QueueInner, pool: Arc<DecompressPool>) -> Self {
        let (tx, rx) = mpsc::channel();
        #[cfg(test)]
        let parallel_zlib = queue.pool_override.get().is_some() || parallel_zlib_enabled();
        #[cfg(not(test))]
        let parallel_zlib = parallel_zlib_enabled();
        let parallel_bcpack = queue.parallel_bcpack_enabled();
        Self {
            queue,
            pool,
            tx,
            rx,
            in_flight: VecDeque::new(),
            completed: HashMap::new(),
            outstanding_workers: 0,
            parallel_zlib,
            parallel_bcpack,
            hol_bypasses: 0,
        }
    }

    fn decode_kind(&self, req: &Request) -> Option<DecodeKind> {
        if req.swizzle() != 0 {
            return None;
        }
        let bc = req.bcpack();
        if bc != 0 {
            if !self.parallel_bcpack || !crate::hle::bcpack::can_decode(bc) {
                return None;
            }
            if req.zlib() {
                let exact_stage1 = req.intermediate_size != 0;
                let stage1_limit = if exact_stage1 { req.intermediate_size } else { req.destination_size } as usize;
                return Some(DecodeKind::ZlibThenBcpack { mode: bc, stage1_limit, exact_stage1 });
            }
            return Some(DecodeKind::Bcpack { mode: bc });
        }
        if self.parallel_zlib && req.zlib() && !req.memory_source() {
            let target_size = if req.intermediate_size == 0 { req.destination_size } else { req.intermediate_size } as usize;
            return Some(DecodeKind::Zlib { target_size });
        }
        None
    }

    fn charge(&self, req: &Request, kind: DecodeKind) -> Option<TaskCharge> {
        let output_bytes = kind.output_bytes(req.destination_size as usize);
        let base = (req.source_size as usize)
            .checked_add(output_bytes)?
            .checked_add(kind.codec_state_bytes())?;
        if base > self.pool.shared.budget.max {
            return None;
        }
        // Account for transient worker scratch while clamping total charge to `budget.max` so a
        // single large chunk whose staging fits still runs alone without deadlocking while
        // excluding concurrent decodes.
        let scratch = kind.scratch_bytes(output_bytes).min(self.pool.shared.budget.max - base);
        Some(TaskCharge { total: base + scratch, scratch })
    }

    fn memory_source_conflicts(&self, req: &Request) -> bool {
        if self.in_flight.is_empty() {
            return false;
        }
        if req.source_physical_pages() {
            return true;
        }
        self.in_flight.iter().any(|t| {
            t.req.dest_physical_pages()
                || virtual_ranges_may_overlap(
                    req.source,
                    req.source_size as usize,
                    t.req.destination,
                    t.req.destination_size as usize,
                )
        })
    }

    fn can_hol_bypass(&self, req: &Request) -> bool {
        self.parallel_bcpack
            && self.hol_bypasses < MAX_HOL_BYPASS
            && is_hol_bypass_candidate(req)
            && self.in_flight.iter().any(|t| t.req.bcpack() != 0)
            && !self.in_flight.iter().any(|t| requests_may_conflict(req, &t.req))
    }

    fn retire_ready(&mut self, since_status: &mut HRESULT) {
        let mut retired_any = false;
        while let Some(front) = self.in_flight.front() {
            let Some(result) = self.completed.remove(&front.seq) else { break };
            let task = self.in_flight.pop_front().unwrap();
            retired_any = true;
            if !self.queue.closed.load(Ordering::Acquire) {
                self.retire_one(task, result, since_status);
            }
        }
        if retired_any || self.in_flight.is_empty() {
            self.hol_bypasses = 0;
        }
    }

    fn accept(&mut self, result: DecompressResult, since_status: &mut HRESULT) {
        let seq = result.seq;
        self.outstanding_workers -= 1;
        self.completed.insert(seq, result.result);
        self.retire_ready(since_status);
        #[cfg(test)]
        notify_test(self.queue, TestEvent::Prepared(seq));
    }

    fn collect_ready(&mut self, since_status: &mut HRESULT) {
        self.retire_ready(since_status);
        while let Ok(result) = self.rx.try_recv() {
            self.accept(result, since_status);
        }
    }

    fn wait_for_result(&mut self, since_status: &mut HRESULT) {
        // All dispatched workers send a completion even if an individual decoder panics.
        // In particular, do not block on this channel for a queue containing only ready errors.
        if self.outstanding_workers != 0 {
            if let Ok(result) = self.rx.recv() {
                self.accept(result, since_status);
                return;
            }
            self.outstanding_workers = 0;
        }
        for task in &self.in_flight {
            self.completed.entry(task.seq).or_insert(Err(E_ABORT));
        }
        self.retire_ready(since_status);
    }

    fn reserve(&mut self, cost: usize, since_status: &mut HRESULT) -> Option<Reservation> {
        loop {
            self.collect_ready(since_status);
            if self.queue.closed.load(Ordering::Acquire) {
                return None;
            }
            let budget = &self.pool.shared.budget;
            if let Some(reservation) = budget.try_reserve(cost) {
                return Some(reservation);
            }
            #[cfg(test)]
            {
                budget.metrics.budget_waits.fetch_add(1, Ordering::Relaxed);
                notify_test(self.queue, TestEvent::BudgetWait);
            }
            if self.in_flight.is_empty() {
                // With no local reservations left, another queue owns the bytes.
                budget.wait_for_capacity(cost, &self.queue.closed);
            } else {
                self.wait_for_result(since_status);
            }
        }
    }

    fn drain(&mut self, since_status: &mut HRESULT) {
        if self.in_flight.is_empty() {
            self.hol_bypasses = 0;
            return;
        }
        self.collect_ready(since_status);
        while !self.in_flight.is_empty() {
            self.wait_for_result(since_status);
        }
        self.hol_bypasses = 0;
    }

    fn start(
        &mut self,
        task: InFlightTask,
        src_pages: Option<&[usize]>,
        kind: DecodeKind,
        charge: TaskCharge,
        since_status: &mut HRESULT,
    ) -> Option<InFlightTask> {
        let seq = task.seq;
        let req = task.req;
        if self.queue.is_cancelled(seq, req.tag) {
            return None;
        }
        let Some(mut reservation) = self.reserve(charge.total, since_status) else { return None };
        // A request waiting for budget has not started. Check cancellation and live physical-RAM
        // headroom once more after waking so an expired TTL or RAM dip during a budget wait falls
        // back to FIFO inline execution before allocating staging buffers.
        if self.queue.closed.load(Ordering::Acquire) || self.queue.is_cancelled(seq, req.tag) {
            return None;
        }
        if !live_parallel_headroom_ok() {
            drop(reservation);
            return Some(task);
        }
        note_request(&req);
        let loaded = (|| {
            let n = req.destination_size as usize;
            if !req.dest_physical_pages() {
                let at = cpu_range(req.destination as usize, n).ok_or(E_ACCESS_VIOLATION)?;
                if !with_pages_here(at, n, "asked", || in_sparse_memory(at, n) || writable(at, n)) {
                    return Err(E_ACCESS_VIOLATION);
                }
            }
            if req.memory_source() {
                let mut input = StagingBuffer::new(reservation.split(req.source_size as usize))?;
                unsafe { read_memory_source(&req, src_pages, &mut input.bytes)? };
                return Ok(input);
            }
            let handle = task.file.as_deref().and_then(FileInner::acquire_reader).ok_or(E_FILE_HANDLE)?;
            let mut input = StagingBuffer::new(reservation.split(req.source_size as usize))?;
            read_exact_at(&handle, req.offset, &mut input.bytes)?;
            Ok(input)
        })();
        self.in_flight.push_back(task);
        match loaded {
            Ok(compressed) => {
                let codec_state = reservation.split(kind.codec_state_bytes());
                let scratch_charge = reservation.split(charge.scratch);
                debug_assert_eq!(reservation.bytes, kind.output_bytes(req.destination_size as usize));
                self.outstanding_workers += 1;
                self.pool.dispatch(DecompressTask {
                    seq,
                    compressed,
                    output: reservation,
                    codec_state,
                    scratch_charge,
                    kind,
                    tx: self.tx.clone(),
                    #[cfg(test)]
                    hook: self.queue.test_hook.get().cloned(),
                });
            }
            Err(hr) => {
                self.completed.insert(seq, Err(hr));
                drop(reservation);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn run_bypass(
        &mut self,
        seq: u64,
        req: Request,
        file: Option<Arc<FileInner>>,
        dest_pages: Option<Vec<usize>>,
        dest_on_stack: bool,
        src_pages: Option<Vec<usize>>,
        since_status: &mut HRESULT,
        file_input: &mut Vec<u8>,
        seq_scratch: &mut WorkerScratch,
    ) {
        if self.queue.closed.load(Ordering::Acquire) || self.queue.is_cancelled(seq, req.tag) {
            return;
        }
        let res = unsafe {
            execute_with_scratch(
                &req,
                file.as_deref(),
                dest_pages.as_deref(),
                dest_on_stack,
                src_pages.as_deref(),
                Some(file_input),
                Some(seq_scratch),
            )
        };
        self.hol_bypasses += 1;
        #[cfg(test)]
        notify_test(self.queue, TestEvent::Bypassed(seq));
        if let Err(hr) = res {
            // Preserve strict FIFO error ordering (FirstError / StatusArray) behind earlier in-flight tasks.
            self.in_flight.push_back(InFlightTask { seq, req, file, dest_pages, dest_on_stack });
            self.completed.insert(seq, Err(hr));
        }
        self.collect_ready(since_status);
    }

    fn retire_one(&self, task: InFlightTask, result: Result<StagingBuffer, HRESULT>, since_status: &mut HRESULT) {
        #[cfg(test)]
        notify_test(self.queue, TestEvent::BeforeRetire(task.seq));
        let result = result.and_then(|payload| {
            let n = task.req.destination_size as usize;
            if task.req.dest_physical_pages() {
                unsafe { deliver_physical_pages(&task.req, task.dest_pages.as_deref(), task.dest_on_stack, &payload.bytes[..n]) }
            } else {
                // (a GPU view's bytes go to its CPU view; the pair may have gone meanwhile)
                let at = cpu_range(task.req.destination as usize, n).ok_or(E_ACCESS_VIOLATION)?;
                // The title can unmap the destination while a decoder runs. The late
                // check resolves lazy pages, and the kernel copy handles a subsequent unmap.
                if write_pages_here(at, n, || (in_sparse_memory(at, n) || writable(at, n)) && (n == 0 || write_destination(at, &payload.bytes[..n]))) {
                    crate::hle::d3d12x::title_textures::note_known_write(at, n);
                    super::verify::copied(at, &payload.bytes[..n]);
                    Ok(())
                } else {
                    Err(E_ACCESS_VIOLATION)
                }
            }
        });
        if let Err(hr) = result {
            self.queue.update_error(hr, task.req, task.file.as_deref(), since_status);
        }
        #[cfg(test)]
        notify_test(self.queue, TestEvent::Retired(task.seq));
    }

    fn run_batch(
        &mut self,
        batch: Vec<Entry>,
        since_status: &mut HRESULT,
        file_input: &mut Vec<u8>,
        seq_scratch: &mut WorkerScratch,
    ) {
        for entry in batch {
            match entry {
                Entry::Request { mut seq, mut req, mut file, mut dest_pages, mut dest_on_stack, src_pages } => {
                    if let Some(kind) = self.decode_kind(&req) {
                        if live_parallel_headroom_ok() {
                            if let Some(charge) = self.charge(&req, kind) {
                                if req.memory_source() && self.memory_source_conflicts(&req) {
                                    self.drain(since_status);
                                }
                                if !self.queue.closed.load(Ordering::Acquire) {
                                    match self.start(
                                        InFlightTask { seq, req, file, dest_pages, dest_on_stack },
                                        src_pages.as_deref(),
                                        kind,
                                        charge,
                                        since_status,
                                    ) {
                                        None => continue,
                                        Some(deferred_inline) => {
                                            // Headroom dropped below floor while waiting for budget:
                                            // fall through to FIFO drain + inline execution.
                                            seq = deferred_inline.seq;
                                            req = deferred_inline.req;
                                            file = deferred_inline.file;
                                            dest_pages = deferred_inline.dest_pages;
                                            dest_on_stack = deferred_inline.dest_on_stack;
                                        }
                                    }
                                } else {
                                    continue;
                                }
                            }
                        }
                    }
                    if !self.in_flight.is_empty() {
                        self.collect_ready(since_status);
                        if self.can_hol_bypass(&req) {
                            self.run_bypass(
                                seq,
                                req,
                                file,
                                dest_pages,
                                dest_on_stack,
                                src_pages,
                                since_status,
                                file_input,
                                seq_scratch,
                            );
                            continue;
                        }
                    }
                    self.drain(since_status);
                    self.queue.run_entry(
                        Entry::Request { seq, req, file, dest_pages, dest_on_stack, src_pages },
                        since_status,
                        Some(file_input),
                        Some(seq_scratch),
                    );
                }
                other => {
                    // Status, Signal, SetEvent, Refused, Gate: always drain FIFO first.
                    self.drain(since_status);
                    self.queue.run_entry(other, since_status, Some(file_input), Some(seq_scratch));
                }
            }
        }
        self.drain(since_status);
    }
}

fn write_destination(at: usize, bytes: &[u8]) -> bool {
    // Use the checked current-process writer so an access fault returns false on Windows and
    // avoids Wine's ptrace-based NtWriteVirtualMemory when ptrace is unavailable.
    unsafe { crate::util::write_current_process_checked(at, bytes) }
}

#[cfg(test)]
fn notify_test(queue: &QueueInner, event: TestEvent) {
    if let Some(hook) = queue.test_hook.get() {
        hook(event);
    }
}

/// Process a single submitted batch through `pool` (used by `SharedQueuePool` workers so
/// Wine/pooled queues share bounded queue threads while still fanning BCPack onto `DecompressPool`).
pub(super) fn run_batch(
    queue: &QueueInner,
    pool: Arc<DecompressPool>,
    batch: Vec<Entry>,
    since_status: &mut HRESULT,
    file_input: &mut Vec<u8>,
    seq_scratch: &mut WorkerScratch,
) {
    let mut pipeline = Pipeline::new(queue, pool);
    pipeline.run_batch(batch, since_status, file_input, seq_scratch);
}

/// Dedicated queue worker loop using `pool` for parallel zlib and BCPack requests, with bounded
/// HoL bypass for small disjoint direct reads ahead of in-flight BCPack work. Drains before any
/// status/fence/event/overlapping barrier or batch boundary so FIFO semantics are preserved.
pub(super) fn run(queue: &QueueInner, pool: Arc<DecompressPool>, rx: mpsc::Receiver<Vec<Entry>>) {
    let mut pipeline = Pipeline::new(queue, pool);
    let mut since_status = S_OK;
    let mut file_input = Vec::new();
    let mut seq_scratch = WorkerScratch::default();
    for batch in rx {
        pipeline.run_batch(batch, &mut since_status, &mut file_input, &mut seq_scratch);
    }
}

#[cfg(test)]
mod tests;

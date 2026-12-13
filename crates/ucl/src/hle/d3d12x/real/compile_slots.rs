//! How many large pipelines the driver compiles at once: their slots, and the memory they wait for.
use super::*;

/// A graphics pipeline whose VS (and PS) are console shaders: recompiled VS/PS + the UCL
/// shader ABI root signature. None: not console shaders, or not translatable (the caller
/// goes on with the title's description and the stand-in fallback).
/// A compute pipeline with a console CS: `None` = not a console shader, `Some(Err)` = console
/// shader the recompiler could not take, `Some(Ok(hr))` = translated pipeline created (or the
/// driver's verdict on it).
/// DXIL size from which a pipeline's driver compile is "huge" (default 256 KB, `UCL_HUGE_PSO_BYTES`):
/// a compute one goes to the background, and any of them built on an `ucl-pso*` worker waits
/// for one of the `UCL_HUGE_PSO_CONCURRENCY` slots. NVIDIA's compiler (nvgpucomp64) takes
/// minutes and ~1 GB for a 1 – 2 MB program; ~20 of them at once (one per worker) were slower
/// in total than 1 – 2 at a time. Small programs (ms each) never wait.
pub(in crate::hle::d3d12x) fn huge_pso_bytes() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_count(std::env::var("UCL_HUGE_PSO_BYTES").ok().as_deref(), 256 << 10, 1, usize::MAX))
}

/// `UCL_SKIP_CS_KB=<n>`: the DXIL size in bytes from which a compute program gets no pipeline
/// (a diagnostic); None: not set, 0 or not a number.
pub(super) fn skip_cs_bytes() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| skip_cs_bytes_of(std::env::var("UCL_SKIP_CS_KB").ok().as_deref()))
}

fn skip_cs_bytes_of(v: Option<&str>) -> Option<usize> {
    v.and_then(|v| v.trim().parse::<usize>().ok()).filter(|&kb| kb > 0).map(|kb| kb.saturating_mul(1024))
}

#[cfg(test)]
mod skip_cs_tests;

/// Huge driver compiles at once on the workers (default 1, `UCL_HUGE_PSO_CONCURRENCY`).
fn huge_pso_concurrency() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_count(std::env::var("UCL_HUGE_PSO_CONCURRENCY").ok().as_deref(), 1, 1, 64))
}

/// Hard cap on concurrent huge (`>= 256 KB`) driver compiles even when wanted by a title bind
/// (`UCL_HUGE_PSO_WANTED_CONCURRENCY`, default 2, always `>= huge_pso_concurrency()`). Prevents a
/// burst of lazy compute binds from launching 10+ huge driver compiles simultaneously and spiking
/// process commit into OOM, while still letting a wanted build overtake 1 background build.
fn huge_pso_wanted_concurrency() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let base = huge_pso_concurrency();
        env_count(std::env::var("UCL_HUGE_PSO_WANTED_CONCURRENCY").ok().as_deref(), base.max(2), base, 64)
    })
}

/// A count from the environment: `default` when unset or not a number, clamped to the
/// inclusive range `min..=max`.
fn env_count(v: Option<&str>, default: usize, min: usize, max: usize) -> usize {
    v.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(default).clamp(min, max)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotsMode {
    Fixed,
    Big,
    CachedBlob,
    CachedBlobFixed,
}

impl SlotsMode {
    const fn is_cached_blob(self) -> bool {
        matches!(self, Self::CachedBlob | Self::CachedBlobFixed)
    }
}

/// A counting semaphore: background driver compiles of big or cached-blob programs at once.
pub(super) struct Slots {
    n: Mutex<usize>,
    cv: std::sync::Condvar,
    most: usize,
    wanted_most: usize,
    mode: SlotsMode,
    /// compiles that are not built ahead of their first use or late-replacement waiting for a slot
    urgent: AtomicUsize,
    /// builds actively wanted by a title thread/submit waiting at the gate (`big_compile_turn`):
    /// non-wanted builds must never acquire a slot while `wanted_waiting > 0`
    wanted_waiting: AtomicUsize,
    /// builds actively blocking a title thread (`Build::blocked > 0`) waiting at the gate:
    /// strictly higher priority than merely `wanted` builds and granted +1 emergency slot when
    /// `wanted_most >= 2`
    blocked_waiting: AtomicUsize,
    /// a build ahead of its pipeline's first use may take a slot (`big_compile_turn`)
    ahead: bool,
}

impl Slots {
    const fn new(most: usize, wanted_most: usize) -> Slots {
        Slots {
            n: Mutex::new(0),
            cv: std::sync::Condvar::new(),
            most,
            wanted_most,
            mode: if most == 0 && wanted_most == 0 { SlotsMode::Big } else { SlotsMode::Fixed },
            urgent: AtomicUsize::new(0),
            wanted_waiting: AtomicUsize::new(0),
            blocked_waiting: AtomicUsize::new(0),
            ahead: true,
        }
    }

    const fn new_cached_blob() -> Slots {
        Slots {
            n: Mutex::new(0),
            cv: std::sync::Condvar::new(),
            most: 1,
            wanted_most: 2,
            mode: SlotsMode::CachedBlob,
            urgent: AtomicUsize::new(0),
            wanted_waiting: AtomicUsize::new(0),
            blocked_waiting: AtomicUsize::new(0),
            ahead: true,
        }
    }

    const fn new_cached_blob_fixed(most: usize, wanted_most: usize) -> Slots {
        Slots {
            n: Mutex::new(0),
            cv: std::sync::Condvar::new(),
            most,
            wanted_most,
            mode: SlotsMode::CachedBlobFixed,
            urgent: AtomicUsize::new(0),
            wanted_waiting: AtomicUsize::new(0),
            blocked_waiting: AtomicUsize::new(0),
            ahead: true,
        }
    }

    /// `new` for a lane whose slots no build ahead of its pipeline's first use takes.
    const fn closed_to_ahead(most: usize, wanted_most: usize) -> Slots {
        Slots {
            n: Mutex::new(0),
            cv: std::sync::Condvar::new(),
            most,
            wanted_most,
            mode: SlotsMode::Fixed,
            urgent: AtomicUsize::new(0),
            wanted_waiting: AtomicUsize::new(0),
            blocked_waiting: AtomicUsize::new(0),
            ahead: false,
        }
    }

    /// Returns `(most, wanted_most, allow_blocked_overflow)` for the current phase/memory state.
    fn caps(&self) -> (usize, usize, bool) {
        match self.mode {
            SlotsMode::Fixed | SlotsMode::CachedBlobFixed => (self.most, self.wanted_most, true),
            SlotsMode::Big => (big_compiles_at_once(false), big_compiles_at_once(true), true),
            SlotsMode::CachedBlob => {
                let (most, wanted_most, throttled) = cached_blob_compiles_state();
                (most, wanted_most, !throttled)
            }
        }
    }
}

fn effective_slot_cap(
    most: usize,
    wanted_most: usize,
    allow_blocked_overflow: bool,
    is_blocked: bool,
    is_wanted: bool,
) -> usize {
    if is_blocked && allow_blocked_overflow && wanted_most >= 2 {
        wanted_most.saturating_add(1)
    } else if is_wanted {
        wanted_most
    } else {
        most
    }
}

/// `UCL_COMPILE_SLOTS_RAM_CAP=0` disables bounding huge/piece compile concurrency by physical RAM.
fn parse_ram_cap_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        let s = v.trim();
        s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")
    })
}

fn compile_slots_ram_cap_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_ram_cap_enabled(std::env::var("UCL_COMPILE_SLOTS_RAM_CAP").ok().as_deref()))
}

/// Big (`huge_pso_bytes` to `GIANT_DRIVER_COMPILE`) driver compiles at once in the background
/// (`wanted`: with a bind waiting for one). `UCL_HUGE_PSO_CONCURRENCY` and
/// `UCL_HUGE_PSO_WANTED_CONCURRENCY` fix these numbers when either one is set. Otherwise there is
/// one compile for every `BIG_COMPILE_COMMIT` of free memory left over DXC's reserve, bounded by
/// physical RAM (unless `UCL_COMPILE_SLOTS_RAM_CAP=0`) so a large pagefile on a 16 GiB machine
/// cannot launch 4+ concurrent ~1 GiB driver compiles and spike system commit.
fn big_compiles_at_once(wanted: bool) -> usize {
    use crate::gpu::recomp::dxc;
    static FIXED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let fixed = *FIXED.get_or_init(|| {
        std::env::var_os("UCL_HUGE_PSO_CONCURRENCY").is_some() || std::env::var_os("UCL_HUGE_PSO_WANTED_CONCURRENCY").is_some()
    });
    let base = if wanted { huge_pso_wanted_concurrency() } else { huge_pso_concurrency() };
    if fixed {
        return base;
    }
    let bulk = super::super::pso_async::compile_phase()
        == super::super::pso_async::COMPILE_PHASE_BULK_COMPILE;
    let cores = std::thread::available_parallelism().map_or(4, usize::from);
    big_slots_for_phase(
        base,
        wanted,
        dxc::commit_free(),
        physical_ram_status(),
        dxc::memory_reserve(),
        BIG_COMPILE_COMMIT,
        dxc::compile_threads(),
        compile_slots_ram_cap_enabled(),
        bulk,
        cores,
    )
}

/// The commit one big driver compile is given room for: the 3 GB the class waits for to start
/// (`big_compile_headroom`), half of it once it runs.
const BIG_COMPILE_COMMIT: u64 = 3 << 29;
/// Minimum free commit reserve preserved before expanding huge compile slots during `BulkCompile`.
const BULK_COMPILE_COMMIT_RESERVE: u64 = 4 << 30;

/// Physical-RAM ceiling on concurrent huge driver compiles when `UCL_COMPILE_SLOTS_RAM_CAP` is on.
fn ram_tier_big_cap(total_phys: Option<u64>, wanted: bool) -> usize {
    match total_phys {
        Some(n) if n < 24u64 << 30 => if wanted { 2 } else { 1 },
        Some(n) if n < 48u64 << 30 => if wanted { 3 } else { 2 },
        _ => usize::MAX,
    }
}

/// Bulk-phase ceiling on concurrent wanted huge compiles: scales up to `min(cores/2, 4)` on
/// `< 24 GiB` RAM and `min(cores/2, 6)` on `>= 24 GiB` RAM so multi-minute cold compiles run
/// in parallel instead of serializing behind 2 slots.
fn bulk_ram_tier_big_cap(total_phys: Option<u64>, cores: usize) -> usize {
    let half = (cores / 2).max(2);
    match total_phys {
        Some(n) if n < 24u64 << 30 => half.min(4),
        _ => half.min(6),
    }
}

fn effective_compile_free(commit_free: Option<u64>, avail_phys: Option<u64>, ram_cap: bool) -> Option<u64> {
    if !ram_cap {
        return commit_free;
    }
    match (commit_free, avail_phys) {
        (Some(c), Some(p)) => Some(c.min(p)),
        (Some(c), None) => Some(c),
        (None, Some(p)) => Some(p),
        (None, None) => None,
    }
}

fn big_slots(base: usize, wanted: bool, free: Option<u64>, reserve: u64, each: u64, threads: usize) -> usize {
    let room = free.map_or(0, |free| (free.saturating_sub(reserve) / each.max(1)).min(threads as u64) as usize);
    base.max(room + usize::from(wanted))
}

#[allow(clippy::too_many_arguments)]
fn big_slots_with_ram(
    base: usize,
    wanted: bool,
    commit_free: Option<u64>,
    phys: Option<(u64, u64)>,
    reserve: u64,
    each: u64,
    threads: usize,
    ram_cap: bool,
) -> usize {
    let free = effective_compile_free(commit_free, phys.map(|(_, avail)| avail), ram_cap);
    let slots = big_slots(base, wanted, free, reserve, each, threads);
    if !ram_cap {
        return slots;
    }
    let cap = ram_tier_big_cap(phys.map(|(total, _)| total), wanted).max(base);
    slots.min(cap)
}

/// Phase-aware huge compile concurrency: in `BulkCompile` when a build is wanted, allow extra
/// parallel huge compiles up to `bulk_ram_tier_big_cap` bounded by free commit headroom over
/// `BULK_COMPILE_COMMIT_RESERVE`; in `Gameplay`/`Idle` retain the conservative `big_slots_with_ram`.
#[allow(clippy::too_many_arguments)]
fn big_slots_for_phase(
    base: usize,
    wanted: bool,
    commit_free: Option<u64>,
    phys: Option<(u64, u64)>,
    reserve: u64,
    each: u64,
    threads: usize,
    ram_cap: bool,
    bulk: bool,
    cores: usize,
) -> usize {
    let regular = big_slots_with_ram(base, wanted, commit_free, phys, reserve, each, threads, ram_cap);
    if !(bulk && wanted) {
        return regular;
    }
    let bulk_cap = bulk_ram_tier_big_cap(phys.map(|(total, _)| total), cores).max(base);
    let commit_room = commit_free
        .map_or(base, |c| {
            (c.saturating_sub(BULK_COMPILE_COMMIT_RESERVE) / each.max(1))
                .min(threads as u64) as usize
        })
        .max(base);
    regular.max(commit_room.min(bulk_cap))
}

/// Minimum kernel+user CPU time delta (10 ms in 100 ns FILETIME ticks) counted as active driver
/// compile progress by the sync watchdog.
const CPU_PROGRESS_STEP_100NS: u64 = 100_000;

struct ActiveDriverCompile {
    id: u64,
    tid: u32,
    /// Duplicated thread handle with `THREAD_QUERY_LIMITED_INFORMATION` (`0` if unavailable).
    handle: usize,
    record: Option<u64>,
    dxil_bytes: usize,
    cached: bool,
    last_cpu_100ns: u64,
    started: std::time::Instant,
}

static ACTIVE_DRIVER_COMPILES: Mutex<Vec<ActiveDriverCompile>> = Mutex::new(Vec::new());
static NEXT_ACTIVE_DRIVER_ID: AtomicU64 = AtomicU64::new(1);
static DRIVER_CPU_TICKS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn filetime_u64(ft: windows_sys::Win32::Foundation::FILETIME) -> u64 {
    ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64)
}

pub(in crate::hle::d3d12x) fn thread_cpu_time_100ns(handle: windows_sys::Win32::Foundation::HANDLE) -> Option<u64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetThreadTimes;
    if handle.is_null() {
        return None;
    }
    let (mut creation, mut exit, mut kernel, mut user) = (
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
    );
    let ok = unsafe { GetThreadTimes(handle, &mut creation, &mut exit, &mut kernel, &mut user) };
    (ok != 0).then(|| filetime_u64(kernel).saturating_add(filetime_u64(user)))
}

fn advance_cpu_progress(last_cpu_100ns: &mut u64, sample_cpu_100ns: u64, min_step_100ns: u64) -> bool {
    if sample_cpu_100ns >= last_cpu_100ns.saturating_add(min_step_100ns) {
        *last_cpu_100ns = sample_cpu_100ns;
        true
    } else {
        false
    }
}

struct ActiveDriverCompileGuard {
    id: u64,
}

impl ActiveDriverCompileGuard {
    fn enter(started: std::time::Instant, record: Option<u64>, dxil_bytes: usize, cached: bool) -> Self {
        use windows_sys::Win32::Foundation::{DuplicateHandle, HANDLE};
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, GetCurrentThread, GetCurrentThreadId, THREAD_QUERY_LIMITED_INFORMATION,
        };
        let tid = unsafe { GetCurrentThreadId() };
        let mut dup: HANDLE = std::ptr::null_mut();
        let handle = unsafe {
            let proc = GetCurrentProcess();
            if DuplicateHandle(
                proc,
                GetCurrentThread(),
                proc,
                &mut dup,
                THREAD_QUERY_LIMITED_INFORMATION,
                0,
                0,
            ) != 0
            {
                dup as usize
            } else {
                0
            }
        };
        let last_cpu_100ns = if handle != 0 {
            thread_cpu_time_100ns(handle as HANDLE).unwrap_or(0)
        } else {
            0
        };
        let id = NEXT_ACTIVE_DRIVER_ID.fetch_add(1, Ordering::Relaxed);
        ACTIVE_DRIVER_COMPILES.lock().unwrap_or_else(|e| e.into_inner()).push(ActiveDriverCompile {
            id,
            tid,
            handle,
            record,
            dxil_bytes,
            cached,
            last_cpu_100ns,
            started,
        });
        Self { id }
    }
}

impl Drop for ActiveDriverCompileGuard {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
        let handle = {
            let mut list = ACTIVE_DRIVER_COMPILES.lock().unwrap_or_else(|e| e.into_inner());
            list.iter()
                .position(|e| e.id == self.id)
                .map(|i| list.swap_remove(i).handle)
                .unwrap_or(0)
        };
        if handle != 0 {
            unsafe {
                CloseHandle(handle as HANDLE);
            }
        }
    }
}

/// Sample `GetThreadTimes` across all threads currently inside a driver compile and advance the
/// monotonic progress tick counter whenever any active compile burned at least 10 ms of CPU time.
/// Uses `try_lock` so the sync watchdog can never block on driver compile registration.
pub(in crate::hle::d3d12x) fn sample_active_driver_cpu_progress() -> u64 {
    use windows_sys::Win32::Foundation::HANDLE;
    if let Ok(mut list) = ACTIVE_DRIVER_COMPILES.try_lock() {
        let mut advanced = false;
        for entry in list.iter_mut() {
            if entry.handle == 0 {
                continue;
            }
            if let Some(sample) = thread_cpu_time_100ns(entry.handle as HANDLE) {
                if advance_cpu_progress(&mut entry.last_cpu_100ns, sample, CPU_PROGRESS_STEP_100NS) {
                    advanced = true;
                }
            }
        }
        if advanced {
            DRIVER_CPU_TICKS.fetch_add(1, Ordering::AcqRel);
        }
    }
    DRIVER_CPU_TICKS.load(Ordering::Acquire)
}

/// Lock-free, syscall-free snapshot of cumulative active-driver CPU progress ticks.
pub(in crate::hle::d3d12x) fn active_driver_cpu_progress_snapshot() -> u64 {
    DRIVER_CPU_TICKS.load(Ordering::Acquire)
}

/// Elapsed milliseconds of the longest currently running driver compile (0 when none or contended).
pub(in crate::hle::d3d12x) fn longest_active_driver_compile_ms() -> u64 {
    let Ok(list) = ACTIVE_DRIVER_COMPILES.try_lock() else {
        return 0;
    };
    list.iter()
        .map(|e| e.started.elapsed().as_millis() as u64)
        .max()
        .unwrap_or(0)
}

#[inline]
pub(super) fn is_fresh_driver_compile(
    dxil_bytes: usize,
    elapsed: std::time::Duration,
    max_age: std::time::Duration,
    max_small_bytes: usize,
    cached: bool,
) -> bool {
    !cached && (dxil_bytes >= max_small_bytes || elapsed < max_age)
}

/// Count of active cold driver compiles that still represent real bulk compile work (`None` if
/// contended): cached-blob loads (`cached == true`) are excluded (while still kept in
/// `ACTIVE_DRIVER_COMPILES` for `sample_active_driver_cpu_progress()`), every large cold compile
/// (`dxil_bytes >= max_small_bytes`) counts regardless of age so a long legitimate huge cold
/// compile during loading never drops `COMPILE_PHASE` into `Gameplay`, and small cold compiles
/// (`dxil_bytes < max_small_bytes`) are excluded once older than `max_age` so a wedged small
/// driver compile cannot pin `COMPILE_PHASE` in `BulkCompile` forever.
pub(in crate::hle::d3d12x) fn active_fresh_driver_compile_count(
    max_age: std::time::Duration,
    max_small_bytes: usize,
) -> Option<usize> {
    let list = ACTIVE_DRIVER_COMPILES.try_lock().ok()?;
    Some(
        list.iter()
            .filter(|e| is_fresh_driver_compile(e.dxil_bytes, e.started.elapsed(), max_age, max_small_bytes, e.cached))
            .count(),
    )
}

/// Lock-free-safe summary of threads currently inside driver compiles (tid, record, DXIL bytes,
/// elapsed ms, and cumulative CPU ms) for watchdog cap/ceiling diagnostics so a slow compile can
/// be distinguished from a wedged or spinning driver thread.
pub(in crate::hle::d3d12x) fn active_driver_compiles_summary() -> String {
    use windows_sys::Win32::Foundation::HANDLE;
    let Ok(list) = ACTIVE_DRIVER_COMPILES.try_lock() else {
        return "(locked)".to_string();
    };
    if list.is_empty() {
        return "none".to_string();
    }
    list.iter()
        .map(|e| {
            let rec = e
                .record
                .map_or_else(|| "none".to_string(), |h| format!("{h:016x}"));
            let cpu_ms = if e.handle != 0 {
                thread_cpu_time_100ns(e.handle as HANDLE).unwrap_or(e.last_cpu_100ns) / 10_000
            } else {
                e.last_cpu_100ns / 10_000
            };
            format!(
                "tid={} rec={} {}B elapsed={}ms cpu={}ms",
                e.tid,
                rec,
                e.dxil_bytes,
                e.started.elapsed().as_millis(),
                cpu_ms,
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

pub(in crate::hle::d3d12x) struct SlotGuard(&'static Slots);

impl Drop for SlotGuard {
    fn drop(&mut self) {
        *self.0.n.lock().unwrap() -= 1;
        self.0.cv.notify_all();
    }
}

static BIG_COMPILES: Slots = Slots::new(0, 0);
const AMD_MEDIUM_COMPUTE: usize = 128 << 10;
const MEDIUM_COMPUTE_END: usize = 256 << 10;
pub(super) static MEDIUM_COMPILES: LazyLock<Slots> = LazyLock::new(|| {
    let (default_most, default_wanted_most) = medium_pso_defaults(total_physical_ram());
    let most = env_count(std::env::var("UCL_MEDIUM_PSO_CONCURRENCY").ok().as_deref(), default_most, 1, 64);
    Slots::new(
        most,
        env_count(
            std::env::var("UCL_MEDIUM_PSO_WANTED_CONCURRENCY").ok().as_deref(),
            default_wanted_most.max(most),
            most,
            64,
        ),
    )
});
pub(in crate::hle::d3d12x) const GIANT_DRIVER_COMPILE: usize = 4 << 20;
/// One giant driver compile at a time, a wanted one too, and none of a pipeline nobody has used
/// yet: such a compile takes minutes, and one made ahead of its use held the only slot while a
/// bind waited for another giant one.
static GIANT_COMPILES: Slots = Slots::closed_to_ahead(1, 1);

/// Separate concurrency gate for `driver blob supplied` PSO loads on `ucl-pso*` workers.
/// Cached blobs stay decoupled from cold-compile slots (`BIG_COMPILES` / `MEDIUM_COMPILES`) so
/// they never queue behind slow cold compiles. When `UCL_CACHED_PSO_CONCURRENCY` is unset, adapts
/// by compile phase and live RAM/commit headroom: `(2, 3)` during `Gameplay`/`Idle` (preventing
/// bursts of cached blobs from stalling live frames) and scaling up to `(6, 8)` (capped by
/// `cores/2`) during `BulkCompile` when host memory has headroom (`UCL_CACHED_PSO_CONCURRENCY=0`
/// disables).
pub(super) static CACHED_BLOB_COMPILES: LazyLock<Slots> = LazyLock::new(|| {
    let raw = std::env::var("UCL_CACHED_PSO_CONCURRENCY").ok();
    match raw.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        None => Slots::new_cached_blob(),
        Some(v) => {
            let (most, wanted_most) = cached_pso_concurrency(Some(v));
            Slots::new_cached_blob_fixed(most.max(1), wanted_most.max(most).max(1))
        }
    }
});

pub(super) fn cached_pso_concurrency(raw: Option<&str>) -> (usize, usize) {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some("0") => (0, 0),
        Some(v) => {
            let n = v.parse::<usize>().ok().filter(|&n| n >= 1).map(|n| n.min(64)).unwrap_or(2);
            (n, n.saturating_add(1).min(64))
        }
        None => (2, 3),
    }
}

/// Hysteresis state for `CACHED_BLOB_COMPILES` slots beyond 1 bg / 2 wanted: once available
/// physical RAM drops below `768 MiB` or free commit drops below `4 GiB`, background cached-blob
/// load concurrency caps at `1` (and `+1` blocked overflow disables) until physical RAM recovers
/// to `>= 1024 MiB` AND free commit recovers to `>= 5 GiB`.
static CACHED_BLOB_RAM_THROTTLED: AtomicBool = AtomicBool::new(false);

/// Separate cause classification for `CACHED_BLOB_COMPILES` `(1, 2)` throttling so logs and
/// periodic telemetry directly distinguish RAM/commit hysteresis from hard VRAM reclaim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CachedBlobThrottleCause {
    None,
    RamHysteresis,
    HardReclaim,
    RamAndHardReclaim,
}

impl CachedBlobThrottleCause {
    pub(super) const fn from_flags(ram_throttled: bool, hard_reclaim: bool) -> Self {
        match (ram_throttled, hard_reclaim) {
            (false, false) => Self::None,
            (true, false) => Self::RamHysteresis,
            (false, true) => Self::HardReclaim,
            (true, true) => Self::RamAndHardReclaim,
        }
    }

    pub(super) const fn is_throttled(self) -> bool {
        !matches!(self, Self::None)
    }

    pub(super) const fn has_ram_hysteresis(self) -> bool {
        matches!(self, Self::RamHysteresis | Self::RamAndHardReclaim)
    }

    pub(super) const fn has_hard_reclaim(self) -> bool {
        matches!(self, Self::HardReclaim | Self::RamAndHardReclaim)
    }

    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::RamHysteresis => "ram-hysteresis",
            Self::HardReclaim => "hard-reclaim",
            Self::RamAndHardReclaim => "ram-hysteresis+hard-reclaim",
        }
    }

    const fn as_u32(self) -> u32 {
        match self {
            Self::None => 0,
            Self::RamHysteresis => 1,
            Self::HardReclaim => 2,
            Self::RamAndHardReclaim => 3,
        }
    }

    const fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::RamHysteresis,
            2 => Self::HardReclaim,
            3 => Self::RamAndHardReclaim,
            _ => Self::None,
        }
    }
}

pub(super) struct CachedBlobThrottleTracker {
    cause: AtomicU32,
    ram_hysteresis_hits: AtomicU64,
    hard_reclaim_hits: AtomicU64,
    admitted_unthrottled: AtomicU64,
    admitted_ram_throttled: AtomicU64,
    admitted_hard_reclaim: AtomicU64,
    admitted_both: AtomicU64,
}

impl CachedBlobThrottleTracker {
    pub(super) const fn new() -> Self {
        Self {
            cause: AtomicU32::new(0),
            ram_hysteresis_hits: AtomicU64::new(0),
            hard_reclaim_hits: AtomicU64::new(0),
            admitted_unthrottled: AtomicU64::new(0),
            admitted_ram_throttled: AtomicU64::new(0),
            admitted_hard_reclaim: AtomicU64::new(0),
            admitted_both: AtomicU64::new(0),
        }
    }

    /// Update the active cause and return `Some(prev)` whenever the throttle cause transitions.
    pub(super) fn observe(&self, next: CachedBlobThrottleCause) -> Option<CachedBlobThrottleCause> {
        let prev = CachedBlobThrottleCause::from_u32(self.cause.swap(next.as_u32(), Ordering::AcqRel));
        if prev == next {
            return None;
        }
        if next.has_ram_hysteresis() && !prev.has_ram_hysteresis() {
            self.ram_hysteresis_hits.fetch_add(1, Ordering::Relaxed);
        }
        if next.has_hard_reclaim() && !prev.has_hard_reclaim() {
            self.hard_reclaim_hits.fetch_add(1, Ordering::Relaxed);
        }
        Some(prev)
    }

    /// Attribute one admitted `<256 KB` cached-blob driver call to the active throttle cause.
    pub(super) fn record_admission(&self) {
        match CachedBlobThrottleCause::from_u32(self.cause.load(Ordering::Acquire)) {
            CachedBlobThrottleCause::None => self.admitted_unthrottled.fetch_add(1, Ordering::Relaxed),
            CachedBlobThrottleCause::RamHysteresis => self.admitted_ram_throttled.fetch_add(1, Ordering::Relaxed),
            CachedBlobThrottleCause::HardReclaim => self.admitted_hard_reclaim.fetch_add(1, Ordering::Relaxed),
            CachedBlobThrottleCause::RamAndHardReclaim => self.admitted_both.fetch_add(1, Ordering::Relaxed),
        };
    }

    pub(super) fn format_summary(&self) -> String {
        let cause = CachedBlobThrottleCause::from_u32(self.cause.load(Ordering::Acquire)).as_str();
        let ram_hits = self.ram_hysteresis_hits.load(Ordering::Relaxed);
        let hard_hits = self.hard_reclaim_hits.load(Ordering::Relaxed);
        let ok = self.admitted_unthrottled.load(Ordering::Relaxed);
        let ram = self.admitted_ram_throttled.load(Ordering::Relaxed);
        let hard = self.admitted_hard_reclaim.load(Ordering::Relaxed);
        let both = self.admitted_both.load(Ordering::Relaxed);
        format!(
            "cached-blob throttle={cause} (ram_hysteresis_hits={ram_hits}, hard_reclaim_hits={hard_hits}; admitted ok={ok}, ram={ram}, hard={hard}, both={both})"
        )
    }
}

static CACHED_BLOB_THROTTLE: CachedBlobThrottleTracker = CachedBlobThrottleTracker::new();

pub(super) fn cached_blob_throttle_summary() -> String {
    CACHED_BLOB_THROTTLE.format_summary()
}

pub(super) fn update_cached_blob_ram_throttle(
    currently_throttled: bool,
    avail_phys: Option<u64>,
    commit_free: Option<u64>,
) -> bool {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const PHYS_LOW: u64 = 768 * MIB;
    const PHYS_HIGH: u64 = 1024 * MIB;
    const COMMIT_LOW: u64 = 4 * GIB;
    const COMMIT_HIGH: u64 = 5 * GIB;
    let below_low = avail_phys.is_some_and(|p| p < PHYS_LOW) || commit_free.is_some_and(|c| c < COMMIT_LOW);
    if below_low {
        return true;
    }
    if currently_throttled {
        let recovered = avail_phys.is_none_or(|p| p >= PHYS_HIGH) && commit_free.is_none_or(|c| c >= COMMIT_HIGH);
        !recovered
    } else {
        false
    }
}

/// Phase- and memory-adaptive concurrency for small (`<256 KB`) cached driver-blob loads when
/// `UCL_CACHED_PSO_CONCURRENCY` is unset:
/// - throttled to `(1, 2)` (background capped at `1`, with `+1` blocked emergency overflow
///   disabled) whenever the `768/1024 MiB` physical-RAM + `4/5 GiB` commit hysteresis or hard VRAM
///   pressure is active (`ram_throttled == true`) or memory is below `768 MiB` phys / `4 GiB`
///   commit / unknown, preventing parallel driver blob deserializations from triggering swap storms;
/// - during `BulkCompile`: `(min(cores/2 - 2, 6), min(cores/2, 8))` when memory is ample
///   (`>= 2 GiB` phys and `>= 6 GiB` commit), `(min(max_bg, 4), min(max_wanted, 5))` when
///   moderate (`>= 768 MiB` phys and `>= 4 GiB` commit), `(1, 2)` under tight RAM/commit;
/// - outside `BulkCompile` (`Gameplay` / `Idle`): `(min(max_bg, 4), min(max_wanted, 5))` when
///   memory is ample, `(min(max_bg, 3), min(max_wanted, 4))` when moderate (`>= 768 MiB` phys
///   and `>= 4 GiB` commit — letting 16 GiB hosts drain cached-blob waves at 3–4 concurrency),
///   and `(1, 2)` under tight RAM/commit.
#[cfg(test)]
pub(super) fn cached_blob_slots_for_phase(
    bulk: bool,
    cores: usize,
    avail_phys: Option<u64>,
    commit_free: Option<u64>,
) -> (usize, usize) {
    cached_blob_slots_with_throttle(bulk, cores, avail_phys, commit_free, false)
}

pub(super) fn cached_blob_slots_with_throttle(
    bulk: bool,
    cores: usize,
    avail_phys: Option<u64>,
    commit_free: Option<u64>,
    ram_throttled: bool,
) -> (usize, usize) {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    if ram_throttled {
        return (1, 2);
    }
    let half = (cores / 2).max(3);
    let max_wanted = half.min(8);
    let max_bg = max_wanted.saturating_sub(2).clamp(2, 6);
    let ample = avail_phys.is_some_and(|p| p >= 2 * GIB)
        && commit_free.is_some_and(|c| c >= 6 * GIB);
    if ample {
        return if bulk {
            (max_bg, max_wanted)
        } else {
            (max_bg.min(4), max_wanted.min(5))
        };
    }
    let moderate = commit_free.is_some_and(|c| c >= 4 * GIB)
        && avail_phys.is_some_and(|p| p >= 768 * MIB);
    if moderate {
        return if bulk {
            (max_bg.min(4), max_wanted.min(5))
        } else {
            (max_bg.min(3), max_wanted.min(4))
        };
    }
    (1, 2)
}

/// Cached `(total_phys, avail_phys, avail_commit)` sampled at most every 100 ms so gate loops and
/// slow-blob diagnostics avoid per-call `GlobalMemoryStatusEx` syscalls.
fn cached_memory_status() -> Option<(u64, u64, u64)> {
    const TTL: std::time::Duration = std::time::Duration::from_millis(100);
    static CACHE: Mutex<Option<(std::time::Instant, (u64, u64, u64))>> = Mutex::new(None);
    let now = std::time::Instant::now();
    if let Ok(g) = CACHE.lock() {
        if let Some((at, vals)) = *g {
            if now.saturating_duration_since(at) < TTL {
                return Some(vals);
            }
        }
    }
    let sample = system_memory_status()?;
    if let Ok(mut g) = CACHE.lock() {
        *g = Some((now, sample));
    }
    Some(sample)
}

fn system_memory_status() -> Option<(u64, u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0)
        .then_some((m.ullTotalPhys, m.ullAvailPhys, m.ullAvailPageFile))
}

/// Live `(avail_phys_mb, avail_commit_mb)` snapshot for slow cached-blob diagnostics.
pub(super) fn memory_avail_mb() -> Option<(u64, u64)> {
    cached_memory_status().map(|(_, avail_phys, avail_commit)| (avail_phys >> 20, avail_commit >> 20))
}

#[cfg(test)]
thread_local! {
    static TEST_CACHED_BLOB_THROTTLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn cached_blob_compiles_state() -> (usize, usize, bool) {
    let bulk = super::super::pso_async::compile_phase()
        == super::super::pso_async::COMPILE_PHASE_BULK_COMPILE;
    let cores = std::thread::available_parallelism().map_or(4, usize::from);
    let (avail_phys, commit_free) = match cached_memory_status() {
        Some((_, p, c)) => (Some(p), Some(c)),
        None => (None, None),
    };
    let prev = CACHED_BLOB_RAM_THROTTLED.load(Ordering::Relaxed);
    let ram_throttled = update_cached_blob_ram_throttle(prev, avail_phys, commit_free);
    if ram_throttled != prev {
        CACHED_BLOB_RAM_THROTTLED.store(ram_throttled, Ordering::Relaxed);
    }
    let hard_reclaim = super::super::vram::hard_reclaim_active();
    let cause = CachedBlobThrottleCause::from_flags(ram_throttled, hard_reclaim);
    #[cfg(test)]
    let test_override = TEST_CACHED_BLOB_THROTTLED.with(|c| c.get());
    #[cfg(test)]
    let throttled = test_override.unwrap_or_else(|| cause.is_throttled());
    #[cfg(not(test))]
    let throttled = cause.is_throttled();
    let (most, wanted_most) = cached_blob_slots_with_throttle(bulk, cores, avail_phys, commit_free, throttled);
    #[cfg(test)]
    let record_live = test_override.is_none();
    #[cfg(not(test))]
    let record_live = true;
    if record_live {
        if let Some(prev_cause) = CACHED_BLOB_THROTTLE.observe(cause) {
            if !cfg!(test) {
                crate::xlog_info!(
                    "D3D12.X: cached-blob throttle {} -> {} (slots=({}, {}), ram_hysteresis={}, hard_reclaim={}, avail_phys={} MB, avail_commit={} MB, bulk={})",
                    prev_cause.as_str(),
                    cause.as_str(),
                    most,
                    wanted_most,
                    ram_throttled,
                    hard_reclaim,
                    avail_phys.map_or(0, |b| b >> 20),
                    commit_free.map_or(0, |b| b >> 20),
                    bulk,
                );
            }
        }
    }
    (most, wanted_most, throttled)
}

fn cached_pso_gate_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cached_pso_concurrency(std::env::var("UCL_CACHED_PSO_CONCURRENCY").ok().as_deref()).0 > 0)
}

fn compile_slots(bytes: usize) -> &'static Slots {
    if bytes >= GIANT_DRIVER_COMPILE { &GIANT_COMPILES } else { &BIG_COMPILES }
}

/// Returns `(total_physical_bytes, available_physical_bytes)` from Windows, or `None` on failure.
fn physical_ram_status() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some((m.ullTotalPhys, m.ullAvailPhys))
}

fn total_physical_ram() -> Option<u64> {
    physical_ram_status().map(|(total, _)| total)
}

fn medium_pso_defaults(total_phys: Option<u64>) -> (usize, usize) {
    if total_phys.is_some_and(|n| n < 32u64 << 30) { (2, 3) } else { (3, 4) }
}

/// AMD's compiler takes tens of seconds and over 1 GiB per cold 128–256 KiB compute PSO.
/// Keep that AMD-only class separate from the existing >=256 KiB gate: graphics and other
/// vendors retain their current parallelism, while a multi-minute huge compile cannot block it.
pub(super) fn medium_compute_compile(kind: &str, bytes: usize, huge_bytes: usize, vendor: u32) -> bool {
    vendor == 0x1002
        && (kind == "compute" || kind == "compute retry")
        && bytes >= AMD_MEDIUM_COMPUTE
        && bytes < huge_bytes.min(MEDIUM_COMPUTE_END)
}

/// A driver compile of `bytes` of DXIL through `build`: a huge one on an `ucl-pso*` worker
/// waits for its slot first (`big_compile_turn`; not a title thread's; one the title waits for
/// does not wait for free commit and may take one of `Slots::wanted_most`). Logs its time, size
/// and whether it was gated. (Every pipeline path passes its record
/// to `driver_compile_identified` now; the gate's tests use this form.)
#[cfg(test)]
fn driver_compile<R>(kind: &str, bytes: usize, gate: bool, build: impl FnOnce() -> R) -> R {
    driver_compile_identified(kind, bytes, gate, None, false, build).0
}

/// `UCL_PSO_TRACE=1`: every driver compile is logged, not only huge ones.
pub(super) fn pso_trace() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("UCL_PSO_TRACE").is_ok_and(|v| v.trim() == "1"))
}

/// A timed driver compile with the console record's hash (`fnv64` of the shader container, as in
/// `[SHADER]` lines and `ucl shaders --measure-pso`) and whether a driver blob was supplied.
/// Also returns the time spent in the driver alone (not waiting for a slot).
pub(super) fn driver_compile_identified<R>(kind: &str, bytes: usize, gate: bool, record: Option<u64>, cached: bool, build: impl FnOnce() -> R) -> (R, std::time::Duration) {
    let huge_bytes = huge_pso_bytes();
    let worker = std::thread::current().name().is_some_and(|n| n.starts_with("ucl-pso"));
    let medium = gate && worker && medium_compute_compile(kind, bytes, huge_bytes, ADAPTER_VENDOR.load(Ordering::Acquire));
    let huge = gate && worker && bytes >= huge_bytes;
    let cached_gated = cached && worker && !medium && !huge && cached_pso_gate_enabled();
    let gated = medium || huge || cached_gated;
    let waited = std::time::Instant::now();
    let gate_stall = gated.then(|| crate::stall::span(crate::stall::StallKind::DriverCompileGate)).flatten();
    let _slot = gated.then(|| {
        let _waiting = (!cached_gated).then(|| DRIVER_BUILDS.waiting());
        if cached_gated {
            let guard = big_compile_turn_with_priority(
                &CACHED_BLOB_COMPILES,
                || true,
                super::super::pso_async::build_is_blocked,
                super::super::pso_async::build_is_wanted,
                super::super::pso_async::build_is_ahead,
                super::super::pso_async::build_yields_to_urgent,
            );
            CACHED_BLOB_THROTTLE.record_admission();
            guard
        } else if medium {
            big_compile_turn_with_priority(
                &MEDIUM_COMPILES,
                || big_compile_commit_free(big_compile_headroom(bytes)),
                super::super::pso_async::build_is_blocked,
                super::super::pso_async::build_is_wanted,
                super::super::pso_async::build_is_ahead,
                super::super::pso_async::build_yields_to_urgent,
            )
        } else {
            huge_compile_turn(bytes)
        }
    });
    drop(gate_stall);
    let waited = waited.elapsed();
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed) + 1;
    let log = pso_trace() || bytes >= huge_bytes || medium;
    if bytes >= huge_bytes {
        super::super::pso_async::note_huge();
    }
    if log {
        let record = record.map_or_else(
            || if cached { ", driver blob supplied".to_string() } else { String::new() },
            |hash| format!(", record {hash:016x}, driver blob {}", if cached { "supplied" } else { "absent" }),
        );
        let stages = if kind.starts_with("graphics") { GRAPHICS_STAGES.with(|s| s.get()) } else { None };
        let before = stages.map_or_else(String::new, |(vs, ps)| stage_note(super::super::pso_async::job_elapsed(), vs, ps, waited));
        crate::xlog_info!("D3D12.X: driver compile start #{sequence}: {kind} PSO, {bytes} B DXIL{record}{before}");
    }
    let started = std::time::Instant::now();
    let _blob = BlobSupplied::set(cached);
    let _active = ActiveDriverCompileGuard::enter(started, record, bytes, cached);
    let _in_driver = super::super::pso_async::enter_driver_compile();
    let r = build();
    drop(_in_driver);
    drop(_active);
    let took = started.elapsed();
    super::super::pso_async::note_build_completion();
    super::super::pso_manifest::note(super::super::pso_manifest::Event::Build {
        kind, bytes, record, cached, driver_ms: took.as_millis(), waited_ms: waited.as_millis(),
    });
    if log {
        crate::xlog_info!("D3D12.X: driver compile finish #{sequence}: {kind} PSO, {bytes} B DXIL, {} ms{}", took.as_millis(), gate_note(bytes >= huge_bytes || medium, gated, waited));
    } else if took >= std::time::Duration::from_secs(1) {
        // a slow one below the huge size, logged without UCL_PSO_TRACE too (a title thread's
        // graphics pipelines took 2 - 5 s each, unlogged)
        let record = record.map_or_else(
            || if cached { ", driver blob supplied".to_string() } else { String::new() },
            |hash| format!(", record {hash:016x}, driver blob {}", if cached { "supplied" } else { "absent" }),
        );
        let thread = std::thread::current().name().unwrap_or("title").to_string();
        crate::xlog_info!("D3D12.X: slow driver compile #{sequence}: {kind} PSO, {bytes} B DXIL{record}, {} ms on {thread}", took.as_millis());
    }
    (r, took)
}

thread_local! {
    /// The translation and DXC compile of the VS and the PS of the graphics pipeline this
    /// thread builds (`translated_graphics_pso_once`), for the driver compile log.
    pub(super) static GRAPHICS_STAGES: std::cell::Cell<Option<(std::time::Duration, std::time::Duration)>> = const { std::cell::Cell::new(None) };
}

/// Where a graphics pipeline's time went before the driver's compile (`job`: since its build
/// started on a worker, None elsewhere): the VS's and the PS's translation and DXC compile
/// (waits of DXC for memory included), the wait for the huge-pipeline gate (slot and commit),
/// and the rest (root signature, driver blob lookup). Measured on a retail title: 4 – 7 s for
/// a 300 – 480 KB stage, one after the other, before 3 – 8 s in the driver.
fn stage_note(job: Option<std::time::Duration>, vs: std::time::Duration, ps: std::time::Duration, waited: std::time::Duration) -> String {
    let ms = |d: std::time::Duration| d.as_millis();
    let stages = format!("VS {} ms, PS {} ms, gate {} ms", ms(vs), ms(ps), ms(waited));
    match job {
        Some(job) => format!("; {} ms since its build started: {stages}, other {} ms", ms(job), ms(job.saturating_sub(vs + ps + waited))),
        None => format!("; {stages}"),
    }
}

/// How a logged driver compile went through the huge-pipeline gate.
fn gate_note(huge_size: bool, gated: bool, waited: std::time::Duration) -> String {
    match (huge_size, gated) {
        (false, _) => String::new(),
        (true, true) => format!(", gated (waited {} ms)", waited.as_millis()),
        (true, false) => ", huge, ungated here (a title thread's, cached, or gated by its caller)".to_string(),
    }
}

/// A cached-blob attempt should be quick and must not take a cold-compile slot. Its retry
/// without the rejected blob is a cold compile and does take one.
pub(super) fn gate_compute_driver_compile(has_cached_blob: bool) -> bool {
    !has_cached_blob
}

/// Before a big driver compile in the background: its turn – unwanted builds wait for both
/// `slots.most()` and commit headroom (`commit_free`, from `big_compile_headroom`) before taking a
/// slot so an unwanted commit-blocked compile never starves a wanted build. When a title thread
/// waits for the pipeline (`wanted`), it bypasses the commit wait, can use up to
/// `slots.wanted_most()` (default 2 for `>= 256 KB`, 1 for `>= 4 MiB` giant shaders), and strictly
/// preempts every non-wanted waiter via `slots.wanted_waiting`. A build ahead of the pipeline's
/// first use (`ahead`) or a late/whole-replacement build (`late`, including `ucl-pso-whole`)
/// yields to `slots.urgent > 0` so blocked/needed builds go first. In a lane closed to builds
/// ahead (`Slots::ahead`: giant compiles), `ahead` takes no slot at all until its pipeline is
/// used, while `late` may still proceed once no urgent/wanted build is waiting.
pub(super) fn big_compile_turn(slots: &'static Slots, commit_free: impl Fn() -> bool, wanted: impl Fn() -> bool, ahead: impl Fn() -> bool) -> SlotGuard {
    big_compile_turn_with_late(slots, commit_free, wanted, ahead, || false)
}

pub(super) fn big_compile_turn_with_late(
    slots: &'static Slots,
    commit_free: impl Fn() -> bool,
    wanted: impl Fn() -> bool,
    ahead: impl Fn() -> bool,
    late: impl Fn() -> bool,
) -> SlotGuard {
    big_compile_turn_with_priority(slots, commit_free, || false, wanted, ahead, late)
}

pub(super) fn big_compile_turn_with_priority(
    slots: &'static Slots,
    commit_free: impl Fn() -> bool,
    blocked: impl Fn() -> bool,
    wanted: impl Fn() -> bool,
    ahead: impl Fn() -> bool,
    late: impl Fn() -> bool,
) -> SlotGuard {
    struct WaitCounts<'a> {
        slots: &'a Slots,
        urgent: bool,
        wanted: bool,
        blocked: bool,
    }
    impl WaitCounts<'_> {
        fn set(&mut self, urgent: bool, wanted: bool, blocked: bool) {
            if self.urgent != urgent {
                if urgent {
                    self.slots.urgent.fetch_add(1, Ordering::AcqRel);
                } else {
                    self.slots.urgent.fetch_sub(1, Ordering::AcqRel);
                }
                self.urgent = urgent;
            }
            if self.wanted != wanted {
                if wanted {
                    self.slots.wanted_waiting.fetch_add(1, Ordering::AcqRel);
                } else {
                    self.slots.wanted_waiting.fetch_sub(1, Ordering::AcqRel);
                }
                self.wanted = wanted;
            }
            if self.blocked != blocked {
                if blocked {
                    self.slots.blocked_waiting.fetch_add(1, Ordering::AcqRel);
                } else {
                    self.slots.blocked_waiting.fetch_sub(1, Ordering::AcqRel);
                }
                self.blocked = blocked;
            }
        }
    }
    impl Drop for WaitCounts<'_> {
        fn drop(&mut self) {
            self.set(false, false, false);
        }
    }

    const LOOK: std::time::Duration = std::time::Duration::from_millis(50);
    let mut n = slots.n.lock().unwrap();
    let mut counts = WaitCounts { slots, urgent: false, wanted: false, blocked: false };
    let mut parked = None;
    let guard = loop {
        let is_blocked = blocked();
        let is_wanted = is_blocked || wanted();
        let (most, wanted_cap, allow_blocked_overflow) = slots.caps();
        let cap = effective_slot_cap(most, wanted_cap, allow_blocked_overflow, is_blocked, is_wanted);
        let is_ahead = !is_wanted && ahead();
        let is_late = !is_wanted && !is_ahead && late();
        let yields_to_urgent = is_ahead || is_late;
        let open = slots.ahead || !is_ahead;
        let blocked_by_blocked = !is_blocked && slots.blocked_waiting.load(Ordering::Acquire) > 0;
        let blocked_by_wanted = !is_wanted && slots.wanted_waiting.load(Ordering::Acquire) > 0;
        let blocked_by_urgent = yields_to_urgent && slots.urgent.load(Ordering::Acquire) > 0;
        if open
            && *n < cap
            && (is_wanted || commit_free())
            && !blocked_by_blocked
            && !blocked_by_wanted
            && !blocked_by_urgent
        {
            *n += 1;
            let had_waiter = counts.blocked || counts.wanted || counts.urgent;
            counts.set(false, false, false);
            if had_waiter {
                slots.cv.notify_all();
            }
            break SlotGuard(slots);
        }
        let prev_blocked = counts.blocked;
        let prev_wanted = counts.wanted;
        let prev_urgent = counts.urgent;
        counts.set(!yields_to_urgent, is_wanted, is_blocked);
        if (prev_blocked && !counts.blocked)
            || (prev_wanted && !counts.wanted)
            || (prev_urgent && !counts.urgent)
        {
            slots.cv.notify_all();
        }
        if parked.is_none() && !slots.mode.is_cached_blob() {
            parked = Some(super::super::pso_async::parked_for_big_compile());
        }
        n = slots.cv.wait_timeout(n, LOOK).unwrap().0;
    };
    drop(counts);
    guard
}

/// `big_compile_turn_with_priority` of a huge driver compile of `bytes` on a worker. A build ahead
/// of its pipeline's first use in a lane closed to it waits there until the pipeline is used; on a
/// backlog worker another worker takes its place meanwhile (`pso_async::build_parks`).
pub(in crate::hle::d3d12x) fn huge_compile_turn(bytes: usize) -> SlotGuard {
    let slots = compile_slots(bytes);
    if !slots.ahead && super::super::pso_async::build_is_ahead() {
        super::super::pso_async::build_parks();
    }
    big_compile_turn_with_priority(
        slots,
        || big_compile_commit_free(headroom_for(bytes, super::super::pso_async::build_is_late())),
        super::super::pso_async::build_is_blocked,
        super::super::pso_async::build_is_wanted,
        super::super::pso_async::build_is_ahead,
        super::super::pso_async::build_yields_to_urgent,
    )
}

/// The commit headroom a huge compile of `bytes` waits for (`big_compile_headroom`), halved for
/// one whose pipeline the title already uses and draws without (`late`): with a wait budget no
/// build stays wanted, and on a machine short of commit every one of them then stood at the gate
/// for the full headroom while the frames that needed them were left out (33 builds held, one for
/// 129 s, with 4.5 GB of commit free and 44,596 draws skipped meanwhile).
fn headroom_for(bytes: usize, late: bool) -> u64 {
    let full = big_compile_headroom(bytes);
    if late { full / 2 } else { full }
}

/// Commit headroom a big driver compile waits for: 3 GB for the class that starts at
/// `huge_pso_bytes()` (each takes ~1.5 GB in the driver), and ~512× the DXIL size above 6 MiB
/// of it — the driver's compile of a 29.8 MB program grew past 14 GB free before it was stopped
/// (#1269), and programs of ~1 MB took several GB each on an 8 GB card (same issue). The floor
/// leaves every program up to 6 MiB of DXIL waiting for exactly what it waited for before.
pub(super) fn big_compile_headroom(dxil_len: usize) -> u64 {
    (3u64 << 30).max(dxil_len as u64 * 512)
}

fn big_compile_avail_for(avail_phys: u64, avail_pagefile: u64, under_wine: bool) -> u64 {
    if under_wine {
        // Wine synthesizes a large pagefile even on unified-memory hosts without swap; bound
        // speculative compiler admission by real free physical memory as well.
        avail_phys.min(avail_pagefile)
    } else {
        avail_pagefile
    }
}

/// That much commit is free (true when that is not known).
pub(in crate::hle::d3d12x) fn big_compile_commit_free(need: u64) -> bool {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return true;
    }
    big_compile_avail_for(m.ullAvailPhys, m.ullAvailPageFile, crate::util::under_wine()) >= need
}

/// The driver compiles of a split program's pieces (`largest`: the biggest one's DXIL) that go
/// on at once: up to `compile_threads`, bounded by free physical RAM and commit left over
/// `dxc::memory_reserve` at `piece_headroom` each (capped at 2 on `< 24 GiB` RAM when
/// `UCL_COMPILE_SLOTS_RAM_CAP` is on), and one when memory is tight or unknown.
pub(crate) fn piece_builds_at_once(count: usize, largest: usize) -> usize {
    use crate::gpu::recomp::dxc;
    pieces_at_once_with_ram(
        count,
        dxc::compile_threads(),
        dxc::commit_free(),
        physical_ram_status(),
        dxc::memory_reserve(),
        piece_headroom(largest),
        compile_slots_ram_cap_enabled(),
    )
}

fn pieces_at_once(count: usize, threads: usize, free: Option<u64>, reserve: u64, each: u64) -> usize {
    let room = free.map_or(1, |free| (free.saturating_sub(reserve) / each.max(1)).min(usize::MAX as u64) as usize);
    room.min(count).min(threads).max(1)
}

fn pieces_at_once_with_ram(
    count: usize,
    threads: usize,
    commit_free: Option<u64>,
    phys: Option<(u64, u64)>,
    reserve: u64,
    each: u64,
    ram_cap: bool,
) -> usize {
    let free = effective_compile_free(commit_free, phys.map(|(_, avail)| avail), ram_cap);
    let n = pieces_at_once(count, threads, free, reserve, each);
    if ram_cap && phys.is_some_and(|(total, _)| total < 24u64 << 30) {
        n.min(2).max(1)
    } else {
        n
    }
}

/// The commit one piece's driver compile may take, with room to spare: a retail title's biggest
/// program's nine pieces (108 KB of DXIL each on average) took 897 MiB of commit at their peak
/// built at once on an NVIDIA driver, 586 MiB one after another (~40 MiB for each one more).
fn piece_headroom(dxil_len: usize) -> u64 {
    (128u64 << 20).max(dxil_len as u64 * 1024)
}

#[cfg(test)]
mod big_slot_tests;

#[cfg(test)]
mod piece_width_tests;

#[cfg(test)]
mod big_compile_tests;

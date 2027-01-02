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

/// Default max DXIL size (`100 KiB`, `UCL_SPECULATIVE_DIRECT_MESH_MAX_KB`) allowed for
/// speculative (`ahead`) direct-mesh driver preloads. Measured on NVIDIA: 15/45 direct-mesh
/// cached-blob loads `>= 100 KiB` took `1..215 s` each vs 2/336 below `100 KiB`. Speculative
/// preloads above this ceiling defer cleanly to first bind so preload workers never monopolize
/// driver compile slots; foreground/demand builds are unaffected.
pub(super) const SPECULATIVE_DIRECT_MESH_DEFAULT_MAX_BYTES: usize = 100 << 10;

pub(super) fn speculative_direct_mesh_max_bytes_for(raw: Option<&str>) -> usize {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => SPECULATIVE_DIRECT_MESH_DEFAULT_MAX_BYTES,
        Some(v) if v.eq_ignore_ascii_case("all") || v.eq_ignore_ascii_case("unlimited") => usize::MAX,
        Some(v) => v
            .parse::<usize>()
            .ok()
            .map_or(SPECULATIVE_DIRECT_MESH_DEFAULT_MAX_BYTES, |kb| kb.saturating_mul(1024)),
    }
}

pub(super) fn speculative_direct_mesh_max_bytes() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        speculative_direct_mesh_max_bytes_for(
            std::env::var("UCL_SPECULATIVE_DIRECT_MESH_MAX_KB").ok().as_deref(),
        )
    })
}

pub(super) fn speculative_direct_mesh_deferred(dxil_bytes: usize) -> bool {
    let max_bytes = speculative_direct_mesh_max_bytes();
    max_bytes != usize::MAX && dxil_bytes >= max_bytes
}

static SPECULATIVE_DIRECT_MESH_DEFERRED: AtomicU64 = AtomicU64::new(0);

pub(super) fn record_speculative_direct_mesh_deferral() -> u64 {
    SPECULATIVE_DIRECT_MESH_DEFERRED.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) fn speculative_direct_mesh_deferred_total() -> u64 {
    SPECULATIVE_DIRECT_MESH_DEFERRED.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GateClass {
    Blocked,
    Wanted,
    Normal,
    Late,
    Ahead,
}

impl GateClass {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Blocked => "blocked",
            Self::Wanted => "wanted",
            Self::Normal => "normal",
            Self::Late => "late",
            Self::Ahead => "ahead",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct SlotAdmission {
    pub(super) lane: &'static str,
    pub(super) class: GateClass,
    pub(super) wanted: bool,
    pub(super) blocked: bool,
    pub(super) ahead: bool,
    pub(super) occupied: usize,
    pub(super) ahead_active: usize,
    pub(super) cap: usize,
    pub(super) most: usize,
    pub(super) wanted_cap: usize,
    pub(super) ahead_cap: usize,
    pub(super) avail_bytes: Option<u64>,
    pub(super) floor_bytes: u64,
    pub(super) reason: &'static str,
}

fn format_opt_u64(v: Option<u64>) -> String {
    v.map_or_else(|| "null".to_string(), |n| n.to_string())
}

/// Unified gate admission/deferral event format (`#2230` / `#2232` / `#2233` / `#2236`): single
/// structured line carrying the exact fields needed by both PSO compile-gate forensics and the
/// RAM governor, keeping shader DXIL bytes strictly separate from RAM grant bytes and marking
/// unmeasured fields `null`.
#[allow(clippy::too_many_arguments)]
pub(super) fn format_gate_grant(
    epoch: u64,
    adm: SlotAdmission,
    kind: &str,
    dxil_bytes: usize,
    cached: bool,
    waited: std::time::Duration,
    driver: std::time::Duration,
    thread: &str,
) -> String {
    format!(
        "gate event epoch={epoch} pool={} owner=pso_compile class={} wanted={} blocked={} ahead={} occupied={} cap_bg={} cap_wanted={} cap_ahead={} ahead_active={} avail_bytes={} floor_bytes={} pending_bytes=null request_bytes=null dxil_bytes={} decision=admit reason={} wait_us={} driver_us={} kind=\"{}\" cached={} thread={}",
        adm.lane,
        adm.class.as_str(),
        adm.wanted,
        adm.blocked,
        adm.ahead,
        adm.occupied,
        adm.most,
        adm.wanted_cap,
        adm.ahead_cap,
        adm.ahead_active,
        format_opt_u64(adm.avail_bytes),
        adm.floor_bytes,
        dxil_bytes,
        adm.reason,
        waited.as_micros(),
        driver.as_micros(),
        kind,
        cached,
        thread,
    )
}

pub(super) fn format_speculative_defer_event(
    kind: &str,
    dxil_bytes: usize,
    max_dxil_bytes: usize,
    thread: &str,
) -> String {
    static DEFER_EPOCH: AtomicU64 = AtomicU64::new(0);
    let epoch = DEFER_EPOCH.fetch_add(1, Ordering::Relaxed) + 1;
    let avail = cached_memory_status().map(|(_, p, _)| p);
    let occupied = *CACHED_BLOB_COMPILES.n.lock().unwrap();
    let ahead_active = CACHED_BLOB_COMPILES.ahead_active.load(Ordering::Acquire);
    let (cap_bg, cap_wanted, _, cap_ahead) = CACHED_BLOB_COMPILES.caps();
    format!(
        "gate event epoch={epoch} pool=cached_blob owner=pso_compile class=ahead wanted=false blocked=false ahead=true occupied={occupied} cap_bg={cap_bg} cap_wanted={cap_wanted} cap_ahead={cap_ahead} ahead_active={ahead_active} avail_bytes={} floor_bytes=null pending_bytes=null request_bytes=null dxil_bytes={dxil_bytes} max_dxil_bytes={max_dxil_bytes} decision=defer reason=speculative_direct_mesh_cap wait_us=0 driver_us=0 kind=\"{kind}\" cached=null thread={thread}",
        format_opt_u64(avail),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotsMode {
    Fixed,
    PcCold,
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
pub(in crate::hle::d3d12x) struct Slots {
    n: Mutex<usize>,
    cv: std::sync::Condvar,
    most: usize,
    wanted_most: usize,
    mode: SlotsMode,
    // Last small cold compute cap, changed under n.
    pc_cold_cap: AtomicUsize,
    /// active speculative (`ahead`) holders currently inside this lane (mutated only under `n`)
    ahead_active: AtomicUsize,
    // Both are read and written only while holding n. Count large cached mesh loads
    // even outside pressure, so a falling budget never admits another over the cap.
    mesh_active: AtomicUsize,
    mesh_limited: AtomicBool,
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
    pub(in crate::hle::d3d12x) const fn new(most: usize, wanted_most: usize) -> Slots {
        Slots {
            n: Mutex::new(0),
            pc_cold_cap: AtomicUsize::new(usize::MAX),
            cv: std::sync::Condvar::new(),
            most,
            wanted_most,
            mode: if most == 0 && wanted_most == 0 { SlotsMode::Big } else { SlotsMode::Fixed },
            ahead_active: AtomicUsize::new(0),
            mesh_active: AtomicUsize::new(0),
            mesh_limited: AtomicBool::new(false),
            urgent: AtomicUsize::new(0),
            wanted_waiting: AtomicUsize::new(0),
            blocked_waiting: AtomicUsize::new(0),
            ahead: true,
        }
    }

    const fn new_cached_blob() -> Slots {
        Slots {
            n: Mutex::new(0),
            pc_cold_cap: AtomicUsize::new(usize::MAX),
            cv: std::sync::Condvar::new(),
            most: 1,
            wanted_most: 2,
            mode: SlotsMode::CachedBlob,
            ahead_active: AtomicUsize::new(0),
            mesh_active: AtomicUsize::new(0),
            mesh_limited: AtomicBool::new(false),
            urgent: AtomicUsize::new(0),
            wanted_waiting: AtomicUsize::new(0),
            blocked_waiting: AtomicUsize::new(0),
            ahead: true,
        }
    }

    const fn new_cached_blob_fixed(most: usize, wanted_most: usize) -> Slots {
        Slots {
            n: Mutex::new(0),
            pc_cold_cap: AtomicUsize::new(usize::MAX),
            cv: std::sync::Condvar::new(),
            most,
            wanted_most,
            mode: SlotsMode::CachedBlobFixed,
            ahead_active: AtomicUsize::new(0),
            mesh_active: AtomicUsize::new(0),
            mesh_limited: AtomicBool::new(false),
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
            pc_cold_cap: AtomicUsize::new(usize::MAX),
            cv: std::sync::Condvar::new(),
            most,
            wanted_most,
            mode: SlotsMode::Fixed,
            ahead_active: AtomicUsize::new(0),
            mesh_active: AtomicUsize::new(0),
            mesh_limited: AtomicBool::new(false),
            urgent: AtomicUsize::new(0),
            wanted_waiting: AtomicUsize::new(0),
            blocked_waiting: AtomicUsize::new(0),
            ahead: false,
        }
    }

    const fn pc_cold() -> Slots {
        let mut lane = Slots::new(1, 1);
        lane.mode = SlotsMode::PcCold;
        lane
    }

    const fn lane_name(&self) -> &'static str {
        match self.mode {
            SlotsMode::CachedBlob | SlotsMode::CachedBlobFixed => "cached_blob",
            SlotsMode::Big => "big",
            SlotsMode::PcCold => "pc_cold_compute",
            SlotsMode::Fixed if !self.ahead => "giant",
            SlotsMode::Fixed => "medium",
        }
    }

    /// Returns `(most, wanted_most, allow_blocked_overflow, ahead_cap)` for the current phase/memory state.
    fn caps(&self) -> (usize, usize, bool, usize) {
        match self.mode {
            SlotsMode::Fixed | SlotsMode::CachedBlobFixed => (self.most, self.wanted_most, true, self.most),
            SlotsMode::PcCold => {
                let cap = self.pc_cold_cap.load(Ordering::Relaxed);
                (cap, cap, false, cap)
            }
            SlotsMode::Big => {
                let most = big_compiles_at_once(false);
                (most, big_compiles_at_once(true), true, most)
            }
            SlotsMode::CachedBlob => {
                let (most, wanted_most, throttled) = cached_blob_compiles_state();
                (most, wanted_most, !throttled, cached_blob_ahead_cap(throttled))
            }
        }
    }
}

/// Maximum concurrent speculative (`ahead`) cached-blob loads admitted into the adaptive
/// `CACHED_BLOB_COMPILES` lane: `0` while memory/VRAM throttling is active (no new speculative
/// work enters under pressure), and `1` while unthrottled so a sudden shrink from `(3, 4)` down
/// to `(1, 2)` can never leave both slots occupied by preloads.
pub(super) const fn cached_blob_ahead_cap(throttled: bool) -> usize {
    if throttled { 0 } else { 1 }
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
    let phys = physical_ram_status();
    let ram_cap = compile_slots_ram_cap_enabled();
    let ram_throttled = if ram_cap {
        let prev = BULK_BIG_RAM_THROTTLED.load(Ordering::Relaxed);
        let next = update_bulk_big_ram_throttle(prev, phys.map(|(_, avail)| avail));
        if next != prev {
            BULK_BIG_RAM_THROTTLED.store(next, Ordering::Relaxed);
        }
        next
    } else {
        false
    };
    big_slots_for_phase_with_throttle(
        base,
        wanted,
        dxc::commit_free(),
        phys,
        dxc::memory_reserve(),
        BIG_COMPILE_COMMIT,
        dxc::compile_threads(),
        ram_cap,
        bulk,
        cores,
        ram_throttled,
    )
}

/// The commit one big driver compile is given room for: the 3 GB the class waits for to start
/// (`big_compile_headroom`), half of it once it runs.
const BIG_COMPILE_COMMIT: u64 = 3 << 29;
/// Minimum free commit reserve preserved before expanding huge compile slots during `BulkCompile`.
const BULK_COMPILE_COMMIT_RESERVE: u64 = 4 << 30;
/// Physical-RAM floor below which extra `BulkCompile` huge slots (`> regular`) are withheld.
const BULK_BIG_PHYS_LOW: u64 = 768 << 20;
/// Physical-RAM recovery threshold (hysteresis) required before re-enabling extra `BulkCompile`
/// huge slots after throttling, preventing oscillation under memory pressure.
const BULK_BIG_PHYS_HIGH: u64 = 1024 << 20;

static BULK_BIG_RAM_THROTTLED: AtomicBool = AtomicBool::new(false);

fn update_bulk_big_ram_throttle(currently_throttled: bool, avail_phys: Option<u64>) -> bool {
    if avail_phys.is_some_and(|p| p < BULK_BIG_PHYS_LOW) {
        return true;
    }
    if currently_throttled {
        !avail_phys.is_none_or(|p| p >= BULK_BIG_PHYS_HIGH)
    } else {
        false
    }
}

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
/// parallel huge compiles (`> regular`) up to `bulk_ram_tier_big_cap` bounded by free commit
/// headroom over `BULK_COMPILE_COMMIT_RESERVE`, gated by live physical-RAM surplus with hysteresis
/// so a large pagefile cannot expand huge compiles above `regular` when available physical RAM is
/// tight while always preserving forward progress (`>= regular`).
#[cfg(test)]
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
    big_slots_for_phase_with_throttle(
        base,
        wanted,
        commit_free,
        phys,
        reserve,
        each,
        threads,
        ram_cap,
        bulk,
        cores,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn big_slots_for_phase_with_throttle(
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
    ram_throttled: bool,
) -> usize {
    let regular = big_slots_with_ram(base, wanted, commit_free, phys, reserve, each, threads, ram_cap);
    if !(bulk && wanted) {
        return regular;
    }
    if ram_cap && (ram_throttled || phys.is_some_and(|(_, avail)| avail < BULK_BIG_PHYS_LOW)) {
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

pub(in crate::hle::d3d12x) struct SlotGuard {
    slots: &'static Slots,
    counted_ahead: bool,
    counted_mesh: bool,
    admission: SlotAdmission,
}

impl SlotGuard {
    pub(super) fn admission(&self) -> SlotAdmission {
        self.admission
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        let mut n = self.slots.n.lock().unwrap();
        *n -= 1;
        if self.counted_mesh {
            self.slots.mesh_active.fetch_sub(1, Ordering::Relaxed);
        }
        if self.counted_ahead {
            self.slots.ahead_active.fetch_sub(1, Ordering::AcqRel);
        }
        drop(n);
        self.slots.cv.notify_all();
    }
}

/// Wake any worker parked at a compile gate after its build or restoration attempt is promoted to
/// foreground/blocking demand so it does not wait for the 50 ms condvar poll interval.
pub(in crate::hle::d3d12x) fn notify_compile_gate_priority() {
    CACHED_BLOB_COMPILES.cv.notify_all();
    BIG_COMPILES.cv.notify_all();
    MEDIUM_COMPILES.cv.notify_all();
    PC_COLD_COMPUTES.cv.notify_all();
    GIANT_COMPILES.cv.notify_all();
}

// Optional PC pressure control for cold compute jobs that otherwise bypass
// the medium and large lanes. Count holders even before memory falls so
// hitting the floor cannot immediately admit another wave of compiles.
static PC_COLD_COMPUTES: Slots = Slots::pc_cold();

pub(in crate::hle::d3d12x) fn notify_pc_cold_demand() {
    if pc_cold_enabled() { PC_COLD_COMPUTES.cv.notify_all(); }
}

fn pc_cold_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_PC_COLD_COMPUTE").is_ok_and(|v| v.trim() == "1"))
}

fn pc_cold_candidate(kind: &str, gate: bool, worker: bool, cached: bool, has_lane: bool) -> bool {
    gate && worker && !cached && !has_lane && matches!(kind, "compute" | "compute retry")
}

fn pc_cold_runtime(title: bool, wine: bool, ram_cap: bool, shared_gate: bool) -> bool {
    title && !wine && ram_cap && !shared_gate
}

// Return to full concurrency only after recovery. Keep at least one
// compile moving, even for an exhausted budget. Missing samples fail open.
fn pc_cold_limit(previous: usize, available: Option<u64>) -> usize {
    match available.map(|bytes| bytes >> 20) {
        Some(0..=511) => 1,
        Some(512..=767) if previous == 1 => 1,
        Some(512..=767) => 2,
        Some(768..=1023) if previous <= 2 => 2,
        _ => usize::MAX,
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
        let spec_dm_deferred = speculative_direct_mesh_deferred_total();
        format!(
            "cached-blob throttle={cause} (ram_hysteresis_hits={ram_hits}, hard_reclaim_hits={hard_hits}; admitted ok={ok}, ram={ram}, hard={hard}, both={both}; spec_dm_deferred={spec_dm_deferred})"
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

fn refresh_cached_blob_throttle_state() -> (CachedBlobThrottleCause, bool, bool, Option<u64>, Option<u64>) {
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
    (cause, ram_throttled, hard_reclaim, avail_phys, commit_free)
}

/// Unified live RAM/VRAM throttle signal shared between `CACHED_BLOB_COMPILES` (`768/1024 MiB`
/// phys + `4/5 GiB` free commit hysteresis + hard VRAM reclaim) and speculative preload/ahead
/// admission (`pso_async::used_pipelines`).
pub(in crate::hle::d3d12x) fn cached_blob_ram_throttled() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_CACHED_BLOB_THROTTLED.with(|c| c.get()) {
        return forced;
    }
    refresh_cached_blob_throttle_state().0.is_throttled()
}

fn cached_blob_compiles_state() -> (usize, usize, bool) {
    let bulk = super::super::pso_async::compile_phase()
        == super::super::pso_async::COMPILE_PHASE_BULK_COMPILE;
    let cores = std::thread::available_parallelism().map_or(4, usize::from);
    let (cause, ram_throttled, hard_reclaim, avail_phys, commit_free) =
        refresh_cached_blob_throttle_state();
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
                    "D3D12.X: cached-blob throttle {} -> {} (slots=({}, {}, ahead={}), ram_hysteresis={}, hard_reclaim={}, avail_phys={} MB, avail_commit={} MB, bulk={})",
                    prev_cause.as_str(),
                    cause.as_str(),
                    most,
                    wanted_most,
                    cached_blob_ahead_cap(throttled),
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

/// A successful cached create can still compile a large mesh program. Its shader
/// length identifies the workload, not an estimate of resident bytes. Keep explicit
/// fixed concurrency, cold compiles, and small or non-mesh hits on the old path.
fn cached_mesh_candidate(mode: SlotsMode, kind: &str, bytes: usize) -> bool {
    mode == SlotsMode::CachedBlob && kind == "direct mesh" && bytes >= 64 << 10
}

/// Return the entry floor while only one heavy cached mesh load may run.
/// Less than 24 GiB of installed RAM gets an earlier physical-memory guard.
/// Reopen only after both physical RAM and commit recover. An unavailable
/// sample is conservative but still permits one demand build to make progress.
fn cached_mesh_limit(limited: bool, memory: Option<(u64, u64, u64)>) -> Option<u64> {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let Some((total, phys, commit)) = memory else { return Some(2 * GIB) };
    let (enter, exit) = if total < 24 * GIB {
        (2 * GIB, 2560 * MIB)
    } else {
        (768 * MIB, GIB)
    };
    (phys < enter || commit < 4 * GIB || (limited && (phys < exit || commit < 5 * GIB)))
        .then_some(enter)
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

/// Whether a worker thread must bail before acquiring a cold driver compile slot under warm-mode
/// cutoff (`is_warm_cutoff() && !build_is_wanted()`).
pub(super) fn should_bail_for_warm_cutoff_for(
    cutoff: bool,
    cached: bool,
    worker: bool,
    wanted: bool,
) -> bool {
    cutoff && !cached && worker && !wanted
}

pub(super) fn should_bail_for_warm_cutoff(cached: bool) -> bool {
    let worker = std::thread::current().name().is_some_and(|n| n.starts_with("ucl-pso"));
    should_bail_for_warm_cutoff_for(
        super::super::pso_async::is_warm_cutoff(),
        cached,
        worker,
        super::super::pso_async::build_is_wanted(),
    )
}

thread_local! {
    /// True when the most recent `driver_compile_identified_*` call on this thread bailed out
    /// before invoking the driver due to warm-mode cutoff (`E_ABORT`, `0 ms` in driver).
    static LAST_COMPILE_CUTOFF_CANCELLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the most recent `driver_compile_identified_*` call on this thread was cancelled
/// pre-driver by warm-mode cutoff (as opposed to an actual driver refusal).
pub(super) fn last_compile_cancelled_by_cutoff() -> bool {
    LAST_COMPILE_CUTOFF_CANCELLED.with(std::cell::Cell::get)
}

/// A timed driver compile with the console record's hash (`fnv64` of the shader container, as in
/// `[SHADER]` lines and `ucl shaders --measure-pso`) and whether a driver blob was supplied.
/// Also returns the time spent in the driver alone (not waiting for a slot).
#[cfg(test)]
pub(super) fn driver_compile_identified<R>(
    kind: &str,
    bytes: usize,
    gate: bool,
    record: Option<u64>,
    cached: bool,
    build: impl FnOnce() -> R,
) -> (R, std::time::Duration) {
    driver_compile_identified_inner(kind, bytes, gate, record, cached, || false, || unreachable!(), |_| None, build)
}

/// Production `HRESULT` driver compile wrapper that honors warm-mode cutoff before acquiring a
/// cold compile slot (bailing cleanly with `E_ABORT` for non-wanted worker compiles).
pub(super) fn driver_compile_identified_hr(
    kind: &str,
    bytes: usize,
    gate: bool,
    record: Option<u64>,
    cached: bool,
    build: impl FnOnce() -> HRESULT,
) -> (HRESULT, std::time::Duration) {
    driver_compile_identified_inner(
        kind,
        bytes,
        gate,
        record,
        cached,
        || should_bail_for_warm_cutoff(cached),
        || crate::util::E_ABORT,
        |hr| Some(*hr >= 0),
        build,
    )
}

#[allow(clippy::too_many_arguments)]
fn driver_compile_identified_inner<R>(
    kind: &str,
    bytes: usize,
    gate: bool,
    record: Option<u64>,
    cached: bool,
    should_bail: impl Fn() -> bool,
    on_bail: impl FnOnce() -> R,
    succeeded_of: impl FnOnce(&R) -> Option<bool>,
    build: impl FnOnce() -> R,
) -> (R, std::time::Duration) {
    LAST_COMPILE_CUTOFF_CANCELLED.with(|c| c.set(false));
    if should_bail() {
        LAST_COMPILE_CUTOFF_CANCELLED.with(|c| c.set(true));
        return (on_bail(), std::time::Duration::ZERO);
    }
    let huge_bytes = huge_pso_bytes();
    let worker = std::thread::current().name().is_some_and(|n| n.starts_with("ucl-pso"));
    let medium = gate && worker && medium_compute_compile(kind, bytes, huge_bytes, ADAPTER_VENDOR.load(Ordering::Acquire));
    let huge = gate && worker && bytes >= huge_bytes;
    let cached_gated = cached && worker && !medium && !huge && cached_pso_gate_enabled();
    let pc_cold = pc_cold_candidate(kind, gate, worker, cached, medium || huge)
        && pc_cold_enabled()
        && pc_cold_runtime(crate::state::boot().is_some(), crate::util::under_wine(),
            compile_slots_ram_cap_enabled(), !critical_single_cold_timeout().is_zero());
    let gated = medium || huge || cached_gated || pc_cold;
    let waited = std::time::Instant::now();
    let gate_stall = gated.then(|| crate::stall::span(crate::stall::StallKind::DriverCompileGate)).flatten();
    if gated {
        super::super::pso_async::note_driver_slot_enter();
    }
    let exclude_deferred_wait = compile_wait_exclude_deferred_enabled();
    let _slot = if gated {
        let _waiting = (!cached_gated && !exclude_deferred_wait).then(|| DRIVER_BUILDS.waiting());
        if cached_gated {
            let lane = &*CACHED_BLOB_COMPILES;
            let guard = if cached_mesh_candidate(lane.mode, kind, bytes) && compile_slots_ram_cap_enabled() {
                try_compile_turn_inner(
                    lane,
                    || true,
                    super::super::pso_async::build_is_blocked,
                    super::super::pso_async::build_is_wanted,
                    super::super::pso_async::build_is_ahead,
                    super::super::pso_async::build_yields_to_urgent,
                    || false,
                    Some(cached_memory_status),
                ).expect("unconditional cached mesh slot")
            } else {
                big_compile_turn_with_priority(
                    lane,
                    || true,
                    super::super::pso_async::build_is_blocked,
                    super::super::pso_async::build_is_wanted,
                    super::super::pso_async::build_is_ahead,
                    super::super::pso_async::build_yields_to_urgent,
                )
            };
            CACHED_BLOB_THROTTLE.record_admission();
            Some(guard)
        } else if pc_cold {
            let Some(guard) = try_compile_turn_inner(
                &PC_COLD_COMPUTES,
                || true,
                super::super::pso_async::build_is_blocked,
                super::super::pso_async::build_is_wanted,
                super::super::pso_async::build_is_ahead,
                super::super::pso_async::build_yields_to_urgent,
                || should_bail(),
                Some(cached_memory_status),
            ) else {
                super::super::pso_async::note_driver_slot_exit(0);
                drop(gate_stall);
                LAST_COMPILE_CUTOFF_CANCELLED.with(|c| c.set(true));
                return (on_bail(), std::time::Duration::ZERO);
            };
            Some(guard)
        } else if medium {
            let Some(guard) = try_big_compile_turn_with_priority(
                &MEDIUM_COMPILES,
                || big_compile_commit_free(big_compile_headroom(bytes)),
                super::super::pso_async::build_is_blocked,
                super::super::pso_async::build_is_wanted,
                super::super::pso_async::build_is_ahead,
                super::super::pso_async::build_yields_to_urgent,
                || should_bail(),
            ) else {
                super::super::pso_async::note_driver_slot_exit(0);
                drop(gate_stall);
                LAST_COMPILE_CUTOFF_CANCELLED.with(|c| c.set(true));
                return (on_bail(), std::time::Duration::ZERO);
            };
            Some(guard)
        } else {
            let Some(guard) = try_huge_compile_turn(
                bytes,
                || should_bail(),
            ) else {
                super::super::pso_async::note_driver_slot_exit(0);
                drop(gate_stall);
                LAST_COMPILE_CUTOFF_CANCELLED.with(|c| c.set(true));
                return (on_bail(), std::time::Duration::ZERO);
            };
            Some(guard)
        }
    } else {
        None
    };
    drop(gate_stall);
    let waited = waited.elapsed();
    let admission = _slot.as_ref().map(SlotGuard::admission);
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed) + 1;
    super::super::pso_async::note_driver_slot_exit(sequence);
    let critical_cold_timeout = critical_single_cold_timeout();
    let critical_cold_min_free_mb = critical_cold_min_free_mb();
    let should_gate_cold = || {
        should_gate_cold_compile(
            super::super::governor::real_free_mb(),
            critical_cold_min_free_mb,
            super::super::governor::level() == super::super::governor::Level::Critical,
        )
    };
    let _critical_cold = (!cached && critical_cold_timeout > std::time::Duration::ZERO)
        .then(|| CRITICAL_COLD_GATE.enter(should_gate_cold(), critical_cold_timeout, should_gate_cold));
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
    let recipe_id = if super::super::pso_recipes::enabled() {
        super::super::pso_recipes::note_compile_start(kind, bytes, record, cached)
    } else {
        None
    };
    let started = std::time::Instant::now();
    let compile_heap_log = !cached && compile_heap_log_enabled();
    let real_free_before = compile_heap_log.then(super::super::governor::real_free_mb).flatten();
    let _blob = BlobSupplied::set(cached);
    let _active = ActiveDriverCompileGuard::enter(started, record, bytes, cached);
    let _active_track = super::super::pso_async::enter_active_driver_compile(kind, sequence, record, bytes);
    let _in_driver = super::super::pso_async::enter_driver_compile();
    let r = build();
    drop(_in_driver);
    drop(_active_track);
    drop(_active);
    let took = started.elapsed();
    if compile_heap_log {
        let real_free_after = super::super::governor::real_free_mb();
        crate::xlog_info!(
            "D3D12.X: cold_compile #{sequence} kind={kind} dxil={bytes}B ms={} real_free_mb={real_free_before:?}->{real_free_after:?}",
            took.as_millis()
        );
    }
    let succeeded = succeeded_of(&r);
    if let Some(id) = recipe_id {
        super::super::pso_recipes::note_compile_finish(id, kind, bytes, record, cached, took.as_millis(), succeeded);
    }
    super::super::pso_async::note_build_completion();
    super::super::pso_manifest::note_driver_build(
        kind,
        bytes,
        record,
        cached,
        took.as_millis(),
        waited.as_millis(),
        succeeded,
    );
    if let Some(adm) = admission {
        if waited >= std::time::Duration::from_millis(500)
            || took >= std::time::Duration::from_secs(1)
            || pso_trace()
        {
            let thread = std::thread::current().name().unwrap_or("title").to_string();
            crate::xlog_info!(
                "D3D12.X: {}",
                format_gate_grant(sequence, adm, kind, bytes, cached, waited, took, &thread),
            );
        }
    }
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
        let gate_suffix = match admission {
            Some(adm) if waited >= std::time::Duration::from_millis(500) => format!(
                " [lane={} class={} waited_ms={} occ={}/{}]",
                adm.lane,
                adm.class.as_str(),
                waited.as_millis(),
                adm.occupied,
                adm.cap,
            ),
            _ => String::new(),
        };
        crate::xlog_info!("D3D12.X: slow driver compile #{sequence}: {kind} PSO, {bytes} B DXIL{record}, {} ms on {thread}{gate_suffix}", took.as_millis());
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
#[cfg(test)]
pub(super) fn big_compile_turn(slots: &'static Slots, commit_free: impl Fn() -> bool, wanted: impl Fn() -> bool, ahead: impl Fn() -> bool) -> SlotGuard {
    big_compile_turn_with_late(slots, commit_free, wanted, ahead, || false)
}

#[cfg(test)]
pub(super) fn big_compile_turn_with_late(
    slots: &'static Slots,
    commit_free: impl Fn() -> bool,
    wanted: impl Fn() -> bool,
    ahead: impl Fn() -> bool,
    late: impl Fn() -> bool,
) -> SlotGuard {
    big_compile_turn_with_priority(slots, commit_free, || false, wanted, ahead, late)
}

pub(in crate::hle::d3d12x) fn big_compile_turn_with_priority(
    slots: &'static Slots,
    commit_free: impl Fn() -> bool,
    blocked: impl Fn() -> bool,
    wanted: impl Fn() -> bool,
    ahead: impl Fn() -> bool,
    late: impl Fn() -> bool,
) -> SlotGuard {
    try_big_compile_turn_with_priority(slots, commit_free, blocked, wanted, ahead, late, || false)
        .expect("unconditional big compile slot")
}

/// Like [`big_compile_turn_with_priority`], returning `None` cleanly whenever `bail()` becomes
/// true before or while waiting for a slot (e.g. warm-mode cutoff for non-wanted cold compiles).
pub(super) fn try_big_compile_turn_with_priority(
    slots: &'static Slots,
    commit_free: impl Fn() -> bool,
    blocked: impl Fn() -> bool,
    wanted: impl Fn() -> bool,
    ahead: impl Fn() -> bool,
    late: impl Fn() -> bool,
    bail: impl Fn() -> bool,
) -> Option<SlotGuard> {
    try_compile_turn_inner(slots, commit_free, blocked, wanted, ahead, late, bail, None)
}

// Same semaphore and priority queue for cheap and heavy loads. Waiters hold
// neither a general slot nor a second permit while waiting for mesh capacity.
#[allow(clippy::too_many_arguments)]
fn try_compile_turn_inner(
    slots: &'static Slots,
    commit_free: impl Fn() -> bool,
    blocked: impl Fn() -> bool,
    wanted: impl Fn() -> bool,
    ahead: impl Fn() -> bool,
    late: impl Fn() -> bool,
    bail: impl Fn() -> bool,
    memory_sample: Option<fn() -> Option<(u64, u64, u64)>>,
) -> Option<SlotGuard> {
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
    let pc_cold = slots.mode == SlotsMode::PcCold;
    let mesh_sample = if pc_cold { None } else { memory_sample };
    let physical = || memory_sample.and_then(|sample| sample()).map(|(_, avail, _)| avail);
    let mut cold_free = if pc_cold { physical() } else { None };
    let mut n = slots.n.lock().unwrap();
    let mut counts = WaitCounts { slots, urgent: false, wanted: false, blocked: false };
    let mut parked = None;
    let adaptive_wait = compile_wait_exclude_deferred_enabled() && !slots.mode.is_cached_blob();
    let mut driver_wait = None;
    let guard = loop {
        if bail() {
            let had_waiter = counts.blocked || counts.wanted || counts.urgent;
            counts.set(false, false, false);
            if had_waiter {
                slots.cv.notify_all();
            }
            return None;
        }
        let is_blocked = blocked();
        let is_wanted = is_blocked || wanted();
        if pc_cold {
            let previous = slots.pc_cold_cap.load(Ordering::Relaxed);
            slots.pc_cold_cap.store(pc_cold_limit(previous, cold_free), Ordering::Relaxed);
        }
        let (most, wanted_cap, allow_blocked_overflow, ahead_cap) = slots.caps();
        // Preserve one emergency slot for the build blocking a title
        // thread even if a background job already holds the last slot.
        let cap = if pc_cold && most == 1 && is_blocked {
            2
        } else {
            effective_slot_cap(most, wanted_cap, allow_blocked_overflow, is_blocked, is_wanted)
        };
        let is_ahead = !is_wanted && ahead();
        let is_late = !is_wanted && !is_ahead && late();
        let yields_to_urgent = is_ahead || is_late;
        let open = !is_ahead || (slots.ahead && slots.ahead_active.load(Ordering::Acquire) < ahead_cap);
        let blocked_by_blocked = !is_blocked && slots.blocked_waiting.load(Ordering::Acquire) > 0;
        let blocked_by_wanted = !is_wanted && slots.wanted_waiting.load(Ordering::Acquire) > 0;
        let blocked_by_urgent = yields_to_urgent && slots.urgent.load(Ordering::Acquire) > 0;
        let mesh_limit = mesh_sample.and_then(|sample| {
            let previous = slots.mesh_limited.load(Ordering::Relaxed);
            let floor = cached_mesh_limit(previous, sample());
            slots.mesh_limited.store(floor.is_some(), Ordering::Relaxed);
            floor
        });
        // Even a blocked build may not start a second large allocation under pressure.
        // The first one always remains eligible under the normal class and lane rules.
        if adaptive_wait {
            let headroom_ok = is_wanted || commit_free();
            if should_count_driver_wait(is_wanted, headroom_ok, true) {
                if driver_wait.is_none() {
                    driver_wait = Some(DRIVER_BUILDS.waiting());
                }
            } else {
                driver_wait = None;
            }
        }
        if open
            && *n < cap
            && (mesh_limit.is_none() || slots.mesh_active.load(Ordering::Relaxed) == 0)
            && (is_wanted || commit_free())
            && !blocked_by_blocked
            && !blocked_by_wanted
            && !blocked_by_urgent
        {
            *n += 1;
            let occupied = *n;
            if mesh_sample.is_some() {
                slots.mesh_active.fetch_add(1, Ordering::Relaxed);
            }
            let ahead_active = if is_ahead {
                slots.ahead_active.fetch_add(1, Ordering::AcqRel) + 1
            } else {
                slots.ahead_active.load(Ordering::Acquire)
            };
            let class = if is_blocked {
                GateClass::Blocked
            } else if is_wanted {
                GateClass::Wanted
            } else if is_ahead {
                GateClass::Ahead
            } else if is_late {
                GateClass::Late
            } else {
                GateClass::Normal
            };
            let (avail_bytes, floor_bytes, reason) = if pc_cold {
                match most {
                    1 => (cold_free, 768u64 << 20, "cold-low"),
                    2 => (cold_free, 1024u64 << 20, "cold-limited"),
                    _ => (cold_free, 0, "ok"),
                }
            } else if slots.mode == SlotsMode::CachedBlob {
                let (cause, _, _, avail_phys, _) = refresh_cached_blob_throttle_state();
                let reason = if cause.is_throttled() { cause.as_str() } else { "ok" };
                if let Some(floor) = mesh_limit {
                    (avail_phys, floor, "mesh-pressure")
                } else {
                    (avail_phys, 768u64 << 20, reason)
                }
            } else {
                let avail_phys = cached_memory_status().map(|(_, p, _)| p);
                (avail_phys, 0, "ok")
            };
            let admission = SlotAdmission {
                lane: slots.lane_name(),
                class,
                wanted: is_wanted,
                blocked: is_blocked,
                ahead: is_ahead,
                occupied,
                ahead_active,
                cap,
                most,
                wanted_cap,
                ahead_cap,
                avail_bytes,
                floor_bytes,
                reason,
            };
            let had_waiter = counts.blocked || counts.wanted || counts.urgent;
            counts.set(false, false, false);
            if had_waiter {
                slots.cv.notify_all();
            }
            break SlotGuard { slots, counted_ahead: is_ahead, counted_mesh: mesh_sample.is_some(), admission };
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
        if !pc_cold && parked.is_none() && !slots.mode.is_cached_blob() {
            parked = Some(super::super::pso_async::parked_for_big_compile());
        }
        n = slots.cv.wait_timeout(n, LOOK).unwrap().0;
        if pc_cold {
            drop(n);
            cold_free = physical();
            n = slots.n.lock().unwrap();
        }
    };
    drop(driver_wait);
    drop(counts);
    Some(guard)
}

pub(super) fn try_huge_compile_turn(bytes: usize, bail: impl Fn() -> bool) -> Option<SlotGuard> {
    if bail() {
        return None;
    }
    let slots = compile_slots(bytes);
    if !slots.ahead && super::super::pso_async::build_is_ahead() {
        super::super::pso_async::build_parks();
    }
    try_big_compile_turn_with_priority(
        slots,
        || big_compile_commit_free(headroom_for(bytes, super::super::pso_async::build_is_late())),
        super::super::pso_async::build_is_blocked,
        super::super::pso_async::build_is_wanted,
        super::super::pso_async::build_is_ahead,
        super::super::pso_async::build_yields_to_urgent,
        bail,
    )
}

/// `big_compile_turn_with_priority` of a huge driver compile of `bytes` on a worker. A build ahead
/// of its pipeline's first use in a lane closed to it waits there until the pipeline is used; on a
/// backlog worker another worker takes its place meanwhile (`pso_async::build_parks`).
#[cfg(test)]
pub(in crate::hle::d3d12x) fn huge_compile_turn(bytes: usize) -> SlotGuard {
    try_huge_compile_turn(bytes, || false).expect("unconditional huge compile slot")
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
fn parse_flag_env(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim),
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
    )
}

/// `UCL_COMPILE_WAIT_EXCLUDE_DEFERRED=1` (default OFF): unwanted builds parked solely on memory
/// headroom deferral do not hold `DRIVER_BUILDS.waiting()`, avoiding stuck `waiting=2` overlays.
fn compile_wait_exclude_deferred_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_flag_env(std::env::var("UCL_COMPILE_WAIT_EXCLUDE_DEFERRED").ok().as_deref()))
}

/// `UCL_BIG_COMPILE_ADAPTIVE_HEADROOM=1` (default OFF): on Wine/UMA, scales the big-compile
/// headroom floor from measured `total_phys` instead of a fixed 3 GiB constant.
fn big_compile_adaptive_headroom_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_flag_env(std::env::var("UCL_BIG_COMPILE_ADAPTIVE_HEADROOM").ok().as_deref()))
}

/// When `exclude_deferred` is true (`UCL_COMPILE_WAIT_EXCLUDE_DEFERRED=1`), unwanted builds parked
/// solely on memory headroom deferral do not hold `DRIVER_BUILDS.waiting()`.
#[inline]
fn should_count_driver_wait(is_wanted: bool, headroom_ok: bool, exclude_deferred: bool) -> bool {
    !exclude_deferred || is_wanted || headroom_ok
}

/// Pure headroom formula for big/medium driver compiles.
/// When `!adaptive` (default OFF), keeps the exact 3 GiB floor (`3 GiB.max(dxil_len * 512)`).
/// When `adaptive` (`UCL_BIG_COMPILE_ADAPTIVE_HEADROOM=1`) on Wine/UMA with known `total_phys`,
/// scales the floor from measured RAM (`(total_phys / 12).clamp(512 MiB, 3 GiB)`).
pub(super) fn big_compile_headroom_for_memory(
    dxil_len: usize,
    total_phys: u64,
    under_wine: bool,
    adaptive: bool,
) -> u64 {
    let base = if adaptive && under_wine && total_phys > 0 {
        (total_phys / 12).clamp(512u64 << 20, 3u64 << 30)
    } else {
        3u64 << 30
    };
    base.max(dxil_len as u64 * 512)
}

pub(super) fn big_compile_headroom(dxil_len: usize) -> u64 {
    let adaptive = big_compile_adaptive_headroom_enabled();
    let total_phys = if adaptive {
        total_physical_ram().unwrap_or(0)
    } else {
        0
    };
    big_compile_headroom_for_memory(dxil_len, total_phys, crate::util::under_wine(), adaptive)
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

#[cfg(test)]
mod warm_cutoff_tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;

    #[test]
    fn warm_cutoff_bails_unwanted_cold_worker_compiles_and_wakes_gate_waiters() {
        assert!(should_bail_for_warm_cutoff_for(true, false, true, false));
        assert!(!should_bail_for_warm_cutoff_for(false, false, true, false));
        assert!(!should_bail_for_warm_cutoff_for(true, true, true, false));
        assert!(!should_bail_for_warm_cutoff_for(true, false, false, false));
        assert!(!should_bail_for_warm_cutoff_for(true, false, true, true));

        let slots: &'static Slots = Box::leak(Box::new(Slots::new(1, 1)));
        let held = big_compile_turn_with_priority(slots, || true, || false, || false, || false, || false);
        let bailed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let bailed_t = bailed.clone();
        let waiter = std::thread::spawn(move || {
            try_big_compile_turn_with_priority(
                slots,
                || true,
                || false,
                || false,
                || false,
                || false,
                || bailed_t.load(Ordering::Acquire),
            )
            .is_none()
        });
        std::thread::sleep(std::time::Duration::from_millis(20));
        bailed.store(true, Ordering::Release);
        slots.cv.notify_all();
        assert!(waiter.join().unwrap(), "parked unwanted compile must bail when cutoff triggers");
        assert_eq!(slots.urgent.load(Ordering::Acquire), 0);
        assert_eq!(slots.wanted_waiting.load(Ordering::Acquire), 0);
        assert_eq!(slots.blocked_waiting.load(Ordering::Acquire), 0);
        drop(held);
    }

    #[test]
    fn pre_driver_cutoff_bail_marks_thread_local_cancelled_and_skips_driver_call() {
        let mut driver_called = false;
        let (hr, took) = driver_compile_identified_inner(
            "compute",
            512 << 10,
            false,
            Some(0x1234),
            false,
            || true,
            || crate::util::E_ABORT,
            |r| Some(*r >= 0),
            || {
                driver_called = true;
                crate::util::S_OK
            },
        );
        assert_eq!(hr, crate::util::E_ABORT);
        assert!(took.is_zero());
        assert!(!driver_called, "cutoff cancellation must bail before entering driver");
        assert!(last_compile_cancelled_by_cutoff());

        // Subsequent non-bailed driver compile clears the thread-local flag even if it fails.
        let (hr2, _) = driver_compile_identified_inner(
            "compute",
            64,
            false,
            Some(0x5678),
            false,
            || false,
            || crate::util::E_ABORT,
            |r| Some(*r >= 0),
            || crate::util::E_INVALIDARG,
        );
        assert_eq!(hr2, crate::util::E_INVALIDARG);
        assert!(!last_compile_cancelled_by_cutoff());
    }
}

#[cfg(test)]
mod bulk_ram_gate_tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;

    #[test]
    fn bulk_big_slots_withheld_below_physical_ram_floor_and_recover_with_hysteresis() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let each = BIG_COMPILE_COMMIT;

        // 16 GiB total, <512 MiB available, 16 GiB free commit, cores >= 8, base = 2, wanted bulk:
        // extra bulk slots (> regular) must be gated off so cap stays at regular == 2 (not 4).
        let low_phys = Some((16 * GIB, 400 * MIB));
        let regular = big_slots_with_ram(2, true, Some(16 * GIB), low_phys, 6 * GIB, each, 12, true);
        assert_eq!(regular, 2);
        let cap = big_slots_for_phase(2, true, Some(16 * GIB), low_phys, 6 * GIB, each, 12, true, true, 8);
        assert_eq!(cap, regular, "low physical RAM must hold bulk wanted cap at regular (2, not 4)");

        // Forward progress is always preserved (>= regular, >= base) even at near-zero physical RAM.
        let tiny_phys = Some((16 * GIB, 64 * MIB));
        assert_eq!(
            big_slots_for_phase(2, true, Some(16 * GIB), tiny_phys, 6 * GIB, each, 12, true, true, 12),
            2
        );
        assert_eq!(
            big_slots_for_phase(1, false, Some(16 * GIB), tiny_phys, 6 * GIB, each, 12, true, true, 12),
            1
        );

        // Hysteresis: latching below 768 MiB stays throttled at 850 MiB (< 1024 MiB recovery floor)
        // and recovers to 4 once physical RAM reaches >= 1024 MiB.
        assert!(update_bulk_big_ram_throttle(false, Some(400 * MIB)));
        assert!(update_bulk_big_ram_throttle(false, Some(767 * MIB)));
        assert!(!update_bulk_big_ram_throttle(false, Some(768 * MIB)));

        let throttled = update_bulk_big_ram_throttle(false, Some(400 * MIB));
        assert!(throttled);
        let mid_phys = Some((16 * GIB, 900 * MIB));
        let still_throttled = update_bulk_big_ram_throttle(throttled, Some(900 * MIB));
        assert!(still_throttled, "must remain latched below 1024 MiB recovery floor");
        assert_eq!(
            big_slots_for_phase_with_throttle(
                2,
                true,
                Some(16 * GIB),
                mid_phys,
                6 * GIB,
                each,
                12,
                true,
                true,
                8,
                still_throttled,
            ),
            2,
            "latched hysteresis must keep extra bulk slots withheld at 900 MiB"
        );

        let recovered_phys = Some((16 * GIB, 1024 * MIB));
        let recovered = update_bulk_big_ram_throttle(still_throttled, Some(1024 * MIB));
        assert!(!recovered, "must release hysteresis once avail phys >= 1024 MiB");
        assert_eq!(
            big_slots_for_phase_with_throttle(
                2,
                true,
                Some(16 * GIB),
                recovered_phys,
                6 * GIB,
                each,
                12,
                true,
                true,
                8,
                recovered,
            ),
            4,
            "extra bulk slots must recover once physical RAM surplus returns"
        );

        // Explicit opt-out (`ram_cap = false`, UCL_COMPILE_SLOTS_RAM_CAP=0) bypasses the gate
        // and admits all commit-room slots (`(16 GiB - 6 GiB) / 1.5 GiB + 1 = 7`).
        assert_eq!(
            big_slots_for_phase_with_throttle(
                2,
                true,
                Some(16 * GIB),
                low_phys,
                6 * GIB,
                each,
                12,
                false,
                true,
                8,
                true,
            ),
            7
        );
    }

    #[test]
    fn adaptive_headroom_scales_with_total_ram_and_keeps_default_3gib() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        assert!(!parse_flag_env(None) && !parse_flag_env(Some("0")) && parse_flag_env(Some("1")));
        // Default OFF keeps exact 3 GiB floor even on 12.5 GiB Wine/UMA.
        assert_eq!(
            big_compile_headroom_for_memory(256 * 1024, 12_512 * MIB, true, false),
            3 * GIB
        );
        // Adaptive ON on 12.5 GiB PS5 UMA: ~1.04 GiB floor (< 1.9 GiB unpins, < 1 GiB throttles).
        let ps5_floor = big_compile_headroom_for_memory(256 * 1024, 12_512 * MIB, true, true);
        assert!(ps5_floor > 1_000 * MIB && ps5_floor < 1_900 * MIB, "unexpected ps5 floor: {ps5_floor}");
        // Huge DXIL still scales up by 512x.
        assert_eq!(
            big_compile_headroom_for_memory(8 * 1024 * 1024, 12_512 * MIB, true, true),
            4 * GIB
        );
        // Non-Wine keeps exact 3 GiB floor.
        assert_eq!(
            big_compile_headroom_for_memory(256 * 1024, 12_512 * MIB, false, true),
            3 * GIB
        );
    }

    #[test]
    fn headroom_deferred_unwanted_build_does_not_pin_driver_waiting() {
        assert!(should_count_driver_wait(false, false, false));
        assert!(!should_count_driver_wait(false, false, true));
        assert!(should_count_driver_wait(true, false, true));
        assert!(should_count_driver_wait(false, true, true));
    }

    #[test]
    fn critical_cold_gate_serializes_when_critical() {
        use std::sync::Arc;
        let gate = Arc::new(CriticalColdGate::new());
        let g1 = gate.clone();
        let (tx_in, rx_in) = std::sync::mpsc::channel();
        let h1 = std::thread::spawn(move || {
            let _guard = g1.enter(true, std::time::Duration::from_secs(2), || true);
            tx_in.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(80));
        });
        rx_in.recv().unwrap();
        let t0 = std::time::Instant::now();
        let _guard2 = gate.enter(true, std::time::Duration::from_secs(2), || true);
        let waited = t0.elapsed();
        drop(_guard2);
        h1.join().unwrap();
        assert!(waited >= std::time::Duration::from_millis(50), "expected wait, got {waited:?}");
        let snap = gate.stats();
        assert_eq!(snap.max_concurrent, 1);
        assert_eq!(snap.waits, 1);
        assert_eq!(snap.timeouts, 0);
        assert_eq!(snap.entered, 2);
    }

    #[test]
    fn critical_cold_gate_counts_compiles_started_before_critical() {
        use std::sync::Arc;
        let gate = Arc::new(CriticalColdGate::new());
        let (tx_in, rx_in) = std::sync::mpsc::channel();
        let (tx_rel, rx_rel) = std::sync::mpsc::channel();
        let rx_rel = Arc::new(Mutex::new(rx_rel));
        let mut hs = Vec::new();
        for _ in 0..2 {
            let g = gate.clone();
            let tx = tx_in.clone();
            let rx = rx_rel.clone();
            hs.push(std::thread::spawn(move || {
                let _guard = g.enter(false, std::time::Duration::from_secs(2), || false);
                tx.send(()).unwrap();
                rx.lock().unwrap().recv().unwrap();
            }));
        }
        rx_in.recv().unwrap();
        rx_in.recv().unwrap();
        assert_eq!(gate.stats().max_concurrent, 2);

        let g3 = gate.clone();
        let (tx3, rx3) = std::sync::mpsc::channel();
        let h3 = std::thread::spawn(move || {
            let _guard = g3.enter(true, std::time::Duration::from_secs(2), || true);
            tx3.send(()).unwrap();
        });
        assert!(rx3.recv_timeout(std::time::Duration::from_millis(60)).is_err(), "3rd compile at critical must wait for pre-critical in-flight compiles");
        tx_rel.send(()).unwrap();
        assert!(rx3.recv_timeout(std::time::Duration::from_millis(60)).is_err(), "3rd compile must still wait while 1 pre-critical compile remains");
        tx_rel.send(()).unwrap();
        rx3.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        h3.join().unwrap();
        for h in hs { h.join().unwrap(); }
        let snap = gate.stats();
        assert_eq!(snap.entered, 3);
        assert_eq!(snap.waits, 1);
        assert_eq!(snap.max_concurrent, 2);
    }

    #[test]
    fn critical_cold_gate_timeout_releases_one_at_a_time() {
        use std::sync::Arc;
        let gate = Arc::new(CriticalColdGate::new());
        let (tx_in, rx_in) = std::sync::mpsc::channel();
        let (tx_done, rx_done) = std::sync::mpsc::channel();
        let g1 = gate.clone();
        let h1 = std::thread::spawn(move || {
            let _guard = g1.enter(true, std::time::Duration::from_secs(5), || true);
            tx_in.send(()).unwrap();
            rx_done.recv().unwrap();
        });
        rx_in.recv().unwrap();

        let (tx_pass, rx_pass) = std::sync::mpsc::channel();
        let t0 = std::time::Instant::now();
        let mut hs = Vec::new();
        for _ in 0..3 {
            let g = gate.clone();
            let tx = tx_pass.clone();
            hs.push(std::thread::spawn(move || {
                let _guard = g.enter(true, std::time::Duration::from_millis(80), || true);
                tx.send(t0.elapsed()).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(400));
            }));
        }
        let p1 = rx_pass.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        let p2 = rx_pass.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        let p3 = rx_pass.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        assert!(p2.saturating_sub(p1) >= std::time::Duration::from_millis(55), "expected staggered release: p1={p1:?} p2={p2:?}");
        assert!(p3.saturating_sub(p2) >= std::time::Duration::from_millis(55), "expected staggered release: p2={p2:?} p3={p3:?}");
        let snap = gate.stats();
        assert_eq!(snap.timeouts, 3);
        assert_eq!(snap.waits, 3);
        assert_eq!(snap.max_concurrent, 4);
        tx_done.send(()).unwrap();
        for h in hs { h.join().unwrap(); }
        h1.join().unwrap();
    }

    #[test]
    fn critical_cold_gate_wakes_promptly_when_leaving_critical() {
        use std::sync::{Arc, atomic::AtomicBool};
        let gate = Arc::new(CriticalColdGate::new());
        let crit = Arc::new(AtomicBool::new(true));
        let (tx_in, rx_in) = std::sync::mpsc::channel();
        let (tx_done, rx_done) = std::sync::mpsc::channel();
        let g1 = gate.clone();
        let c1 = crit.clone();
        let h1 = std::thread::spawn(move || {
            let _guard = g1.enter(true, std::time::Duration::from_secs(5), || c1.load(Ordering::Relaxed));
            tx_in.send(()).unwrap();
            rx_done.recv().unwrap();
        });
        rx_in.recv().unwrap();
        let c2 = crit.clone();
        let flipper = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(60));
            c2.store(false, Ordering::Relaxed);
        });
        let t0 = std::time::Instant::now();
        let _guard2 = gate.enter(true, std::time::Duration::from_secs(5), || crit.load(Ordering::Relaxed));
        let took = t0.elapsed();
        assert!(took < std::time::Duration::from_millis(700), "expected wake within ~250ms of leaving critical, got {took:?}");
        assert_eq!(gate.stats().timeouts, 0);
        tx_done.send(()).unwrap();
        drop(_guard2);
        flipper.join().unwrap();
        h1.join().unwrap();
    }

    #[test]
    fn critical_cold_gate_parses_default_off() {
        assert_eq!(parse_critical_single_cold_ms(None), 0);
        assert_eq!(parse_critical_single_cold_ms(Some("0")), 0);
        assert_eq!(parse_critical_single_cold_ms(Some("15000")), 15000);
    }

    #[test]
    fn critical_cold_min_free_mb_parses_default_600_and_overrides() {
        assert_eq!(critical_cold_min_free_mb_of(None), 600);
        assert_eq!(critical_cold_min_free_mb_of(Some("")), 600);
        assert_eq!(critical_cold_min_free_mb_of(Some("bad")), 600);
        assert_eq!(critical_cold_min_free_mb_of(Some("0")), 1);
        assert_eq!(critical_cold_min_free_mb_of(Some("450")), 450);
        assert_eq!(critical_cold_min_free_mb_of(Some("999999")), 65536);
    }

    #[test]
    fn should_gate_cold_compile_prefers_real_free_over_governor_critical() {
        assert!(!should_gate_cold_compile(Some(1472), 600, true));
        assert!(!should_gate_cold_compile(Some(600), 600, true));
        assert!(should_gate_cold_compile(Some(599), 600, false));
        assert!(should_gate_cold_compile(Some(599), 600, true));
        assert!(should_gate_cold_compile(None, 600, true));
        assert!(!should_gate_cold_compile(None, 600, false));
    }
}

/// Parse `UCL_CRITICAL_SINGLE_COLD_MS` (default `0` = off; positive value enables single cold
/// driver compile serialization when free direct memory is low, with that wait timeout in ms).
fn parse_critical_single_cold_ms(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)
}

fn critical_single_cold_timeout() -> std::time::Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *MS.get_or_init(|| {
        parse_critical_single_cold_ms(std::env::var("UCL_CRITICAL_SINGLE_COLD_MS").ok().as_deref())
    });
    std::time::Duration::from_millis(ms)
}

/// Parse `UCL_CRITICAL_COLD_MIN_FREE_MB` (default `600`, clamped to `1..=65536`).
fn critical_cold_min_free_mb_of(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(600).clamp(1, 65536)
}

fn critical_cold_min_free_mb() -> u32 {
    static MB: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        critical_cold_min_free_mb_of(std::env::var("UCL_CRITICAL_COLD_MIN_FREE_MB").ok().as_deref())
    })
}

/// Prefer real free direct memory (`pieces` before RADV's 512 MiB + 5% Wine headroom subtraction)
/// when available; fall back to `governor::level() == Critical` on older Wine builds.
fn should_gate_cold_compile(real_free_mb: Option<u32>, min_free_mb: u32, governor_critical: bool) -> bool {
    match real_free_mb {
        Some(mb) => mb < min_free_mb,
        None => governor_critical,
    }
}

/// `UCL_COMPILE_HEAP_LOG=1` (default OFF): logs per-cold-compile `kind`, `dxil`, `ms`, and
/// `real_free_mb` delta so RADV's `compile_heap` line pairs cleanly with UCL's compile record.
fn compile_heap_log_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_flag_env(std::env::var("UCL_COMPILE_HEAP_LOG").ok().as_deref()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CriticalColdStats {
    entered: u64,
    waits: u64,
    wait_ms_total: u64,
    timeouts: u64,
    max_concurrent: usize,
}

struct CriticalColdState {
    active: usize,
    last_timeout_pass: Option<std::time::Instant>,
}

struct CriticalColdGate {
    state: Mutex<CriticalColdState>,
    cv: std::sync::Condvar,
    entered: AtomicU64,
    waits: AtomicU64,
    wait_ms_total: AtomicU64,
    timeouts: AtomicU64,
    max_concurrent: AtomicUsize,
}

struct CriticalColdGuard<'a>(&'a CriticalColdGate);

impl Drop for CriticalColdGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.0.state.lock().unwrap();
        st.active = st.active.saturating_sub(1);
        self.0.cv.notify_all();
    }
}

static CRITICAL_COLD_GATE: CriticalColdGate = CriticalColdGate::new();

impl CriticalColdGate {
    const POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(250);

    const fn new() -> Self {
        CriticalColdGate {
            state: Mutex::new(CriticalColdState { active: 0, last_timeout_pass: None }),
            cv: std::sync::Condvar::new(),
            entered: AtomicU64::new(0),
            waits: AtomicU64::new(0),
            wait_ms_total: AtomicU64::new(0),
            timeouts: AtomicU64::new(0),
            max_concurrent: AtomicUsize::new(0),
        }
    }

    fn stats(&self) -> CriticalColdStats {
        CriticalColdStats {
            entered: self.entered.load(Ordering::Relaxed),
            waits: self.waits.load(Ordering::Relaxed),
            wait_ms_total: self.wait_ms_total.load(Ordering::Relaxed),
            timeouts: self.timeouts.load(Ordering::Relaxed),
            max_concurrent: self.max_concurrent.load(Ordering::Relaxed),
        }
    }

    /// Always counts every cold compile while the switch is enabled (even when not critical),
    /// waits only at `critical`, polls every 250 ms to notice recovery promptly, and lets at most
    /// ONE waiter bypass per `timeout` interval (no thundering herd).
    fn enter(
        &self,
        is_critical: bool,
        timeout: std::time::Duration,
        still_critical: impl Fn() -> bool,
    ) -> CriticalColdGuard<'_> {
        let mut st = self.state.lock().unwrap();
        let mut waited_any = false;
        let mut timed_out = false;
        let start = std::time::Instant::now();
        if is_critical && !timeout.is_zero() {
            while st.active > 0 && still_critical() {
                let now = std::time::Instant::now();
                let own_elapsed = now.duration_since(start);
                let bypass_ready = own_elapsed >= timeout
                    && st.last_timeout_pass.is_none_or(|last| now.duration_since(last) >= timeout);
                if bypass_ready {
                    st.last_timeout_pass = Some(now);
                    timed_out = true;
                    break;
                }
                if !waited_any {
                    waited_any = true;
                    self.waits.fetch_add(1, Ordering::Relaxed);
                }
                let own_remain = timeout.saturating_sub(own_elapsed);
                let pace_remain = st
                    .last_timeout_pass
                    .map_or(std::time::Duration::ZERO, |last| timeout.saturating_sub(now.duration_since(last)));
                let wait_for = own_remain.max(pace_remain).min(Self::POLL_INTERVAL);
                let (next, _) = self.cv.wait_timeout(st, wait_for).unwrap();
                st = next;
            }
        }
        st.active += 1;
        let cur = st.active;
        drop(st);
        let mut prev_max = self.max_concurrent.load(Ordering::Relaxed);
        while cur > prev_max {
            match self.max_concurrent.compare_exchange_weak(
                prev_max,
                cur,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => prev_max = actual,
            }
        }
        let entered = self.entered.fetch_add(1, Ordering::Relaxed) + 1;
        let waited_ms = if waited_any { start.elapsed().as_millis() as u64 } else { 0 };
        if waited_ms > 0 {
            self.wait_ms_total.fetch_add(waited_ms, Ordering::Relaxed);
        }
        if timed_out {
            self.timeouts.fetch_add(1, Ordering::Relaxed);
        }
        if waited_any || timed_out || entered % 16 == 0 {
            let snap = self.stats();
            crate::xlog_info!(
                "D3D12.X: critical cold compile gate: entered={} waits={} wait_ms_total={} timeouts={} max_concurrent={} (this_wait_ms={} timed_out={})",
                snap.entered, snap.waits, snap.wait_ms_total, snap.timeouts, snap.max_concurrent, waited_ms, timed_out
            );
        }
        CriticalColdGuard(self)
    }
}

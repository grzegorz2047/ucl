//! A title's command allocator Reset does not take recordings the title still submits.
//!
//! On the PC a list's recording lives in its allocator: after `allocator.Reset()` a list that
//! recorded on it must not be submitted again ("The command allocator was reset after the
//! command list was recorded", debug layer id 541 – the runtime removes the device,
//! 0x887a0001). A retail title does exactly that, which its console lets it: one recording,
//! submitted at 61.6 s, at 63.2 s on a second queue and at 67.8 s again, with the allocator
//! it had been given reset at 67.2 s.
//!
//! So the title's allocator is a name for a PC allocator that changes: at the title's Reset,
//! when lists still hold recordings on the PC allocator in use (or the GPU has not finished
//! them), that one is put aside as it is and the title's allocator goes on with another – one
//! put aside earlier whose lists have all been reset since and whose submits are done, or a new
//! one. A list reset on the title's allocator records on the PC allocator in use. A list holds
//! one recording, so no more allocators are put aside than there are lists.
use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::ffi::c_void;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use crate::util::HRESULT;

#[derive(Default)]
struct Backing {
    /// Raw-address generation: a completed probe must not free a replacement at the same key.
    generation: u64,
    /// PC lists whose recording is on this allocator
    users: HashSet<usize>,
    /// queue → (fence, value after the last submit of one of them)
    marks: HashMap<usize, (ID3D12Fence, u64)>,
    /// Submits reserved before ExecuteCommandLists whose completion is not marked yet.
    submit_pins: usize,
    /// Probe reference transferred from the title's Release while this backing is busy.
    release_owner: Option<ID3D12CommandAllocator>,
    /// Its allocator namespace is gone; release its retained/raw owner once it becomes free.
    retire_when_free: bool,
    /// The driver Reset this backing while idle, and no recording has used it since.
    already_reset: bool,
    /// When this backing was first observed free while put aside (`None` while in active use).
    idle_since: Option<std::time::Instant>,
}

#[derive(Default)]
struct State {
    is_global: bool,
    /// title allocator → the PC allocator in use (absent: itself)
    cur: HashMap<usize, usize>,
    /// title allocator → PC allocators put aside
    aside: HashMap<usize, Vec<usize>>,
    backings: HashMap<usize, Backing>,
    /// Dedicated deferred-dispatch owners whose list is gone but whose submits may still run.
    retiring_own: Vec<ID3D12CommandAllocator>,
    next_backing_generation: u64,
    /// Title allocator -> exact reset operation currently outside this lock.
    resetting: HashMap<usize, u64>,
    next_reset_generation: u64,
    of_list: HashMap<usize, usize>,
    /// title allocator → the type of the lists on it
    types: HashMap<usize, i32>,
    fences: HashMap<usize, Arc<QueueFence>>,
    made: u64,
    swaps: u64,
    /// PC list → its last submit (queue, fence, value after it, recording number then)
    last_submit: HashMap<usize, LastSubmit>,
    /// PC list → recordings so far (a Reset or creation starts the next one)
    recordings: HashMap<usize, u64>,
    /// PC list → object lifetime, so a late reservation cannot mark a reused address.
    list_lifetimes: HashMap<usize, u64>,
    next_list_lifetime: u64,
    resubmits: u64,
    /// (PC list, object lifetime) → reserved submits not yet associated with a queue fence.
    submit_pins: HashMap<(usize, u64), usize>,
}

enum ResetWork {
    Reset { owner: ID3D12CommandAllocator, swap: bool, needed: bool },
    Create { owner: ID3D12CommandAllocator, ty: i32 },
}

struct ResetClaim {
    alloc: usize,
    current: usize,
    token: u64,
    mine: Vec<usize>,
    probes: Vec<BackingProbe>,
    work: ResetWork,
}

struct IdleResetClaim {
    alloc: usize,
    token: u64,
    mine: Vec<usize>,
    probes: Vec<BackingProbe>,
    work: Vec<(BackingProbe, ID3D12CommandAllocator)>,
}

#[derive(Clone)]
struct LastSubmit {
    queue: usize,
    fence: ID3D12Fence,
    value: u64,
    recording: u64,
}

struct QueueFence {
    fence: ID3D12Fence,
    next_value: AtomicU64,
    #[cfg(test)]
    is_test_fake: bool,
}

impl QueueFence {
    fn new(fence: ID3D12Fence) -> Self {
        Self {
            fence,
            next_value: AtomicU64::new(0),
            #[cfg(test)]
            is_test_fake: false,
        }
    }
}

fn same_submit(a: &LastSubmit, b: &LastSubmit) -> bool {
    a.queue == b.queue
        && a.fence.as_raw() == b.fence.as_raw()
        && a.value == b.value
        && a.recording == b.recording
}

impl State {
    fn global() -> Self {
        Self { is_global: true, ..Default::default() }
    }

    fn cur_insert(&mut self, alloc: usize, pc: usize) -> Option<usize> {
        let prev = self.cur.insert(alloc, pc);
        if self.is_global {
            SWAPPED_ALLOCS.insert(alloc, pc);
            if prev.is_none() {
                SWAPPED_ALLOCS_COUNT.fetch_add(1, Ordering::Release);
            }
        }
        prev
    }

    fn cur_remove(&mut self, alloc: usize) -> Option<usize> {
        let prev = self.cur.remove(&alloc);
        if self.is_global && prev.is_some() {
            SWAPPED_ALLOCS.remove(alloc);
            SWAPPED_ALLOCS_COUNT.fetch_sub(1, Ordering::AcqRel);
        }
        prev
    }
}

unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static SWAPPED_ALLOCS: super::sharded::Sharded<usize> = super::sharded::Sharded::new();
static SWAPPED_ALLOCS_COUNT: AtomicUsize = AtomicUsize::new(0);

fn global_state(g: &mut Option<State>) -> &mut State {
    let s = g.get_or_insert_with(State::global);
    s.is_global = true;
    s
}

/// Whether a submit marked at fence `value` must be treated as still in flight given
/// `GetCompletedValue() == completed`. D3D12 returns `u64::MAX` after device removal; treating
/// that as still in flight prevents post-removal title threads from resetting an in-flight list or
/// allocator in place and clobbering DRED diagnostics before the removal report runs.
fn fence_is_in_flight(completed: u64, value: u64) -> bool {
    completed == u64::MAX || completed < value
}

#[derive(Clone)]
struct BackingProbe {
    raw: usize,
    generation: u64,
    users: HashSet<usize>,
    marks: Vec<(usize, ID3D12Fence, u64)>,
    submit_pins: usize,
    release_owner: Option<usize>,
    retire_when_free: bool,
    already_reset: bool,
}

impl BackingProbe {
    fn new(raw: usize, backing: &Backing) -> Self {
        Self {
            raw,
            generation: backing.generation,
            users: backing.users.clone(),
            marks: backing.marks.iter().map(|(&queue, (fence, value))| (queue, fence.clone(), *value)).collect(),
            submit_pins: backing.submit_pins,
            release_owner: backing.release_owner.as_ref().map(|owner| owner.as_raw() as usize),
            retire_when_free: backing.retire_when_free,
            already_reset: backing.already_reset,
        }
    }

    unsafe fn free(&self) -> bool {
        self.users.is_empty()
            && self.submit_pins == 0
            && self
                .marks
                .iter()
                .all(|(_, fence, value)| !fence_is_in_flight(super::real::fence_completed(fence), *value))
    }

    unsafe fn in_flight(&self) -> bool {
        self.submit_pins != 0
            || self
                .marks
                .iter()
                .any(|(_, fence, value)| fence_is_in_flight(super::real::fence_completed(fence), *value))
    }

    fn matches(&self, backing: &Backing) -> bool {
        self.generation == backing.generation
            && self.users == backing.users
            && self.submit_pins == backing.submit_pins
            && self.release_owner == backing.release_owner.as_ref().map(|owner| owner.as_raw() as usize)
            && self.retire_when_free == backing.retire_when_free
            && self.already_reset == backing.already_reset
            && self.marks.len() == backing.marks.len()
            && self.marks.iter().all(|(queue, fence, value)| {
                backing.marks.get(queue).is_some_and(|(current, current_value)| current.as_raw() == fence.as_raw() && current_value == value)
            })
    }
}

fn backing_mut(state: &mut State, raw: usize) -> &mut Backing {
    if !state.backings.contains_key(&raw) {
        state.next_backing_generation = state.next_backing_generation.wrapping_add(1).max(1);
        state.backings.insert(raw, Backing { generation: state.next_backing_generation, ..Default::default() });
    }
    state.backings.get_mut(&raw).unwrap()
}

fn namespace(state: &State, alloc: usize) -> Vec<usize> {
    let mut mine: Vec<_> = state.cur.get(&alloc).into_iter().chain(state.aside.get(&alloc).into_iter().flatten()).chain([&alloc]).copied().collect();
    mine.sort_unstable();
    mine.dedup();
    mine
}

fn namespace_probes(state: &State, alloc: usize) -> (Vec<usize>, Vec<BackingProbe>) {
    let mine = namespace(state, alloc);
    let probes = mine.iter().filter_map(|raw| state.backings.get(raw).map(|backing| BackingProbe::new(*raw, backing))).collect();
    (mine, probes)
}

fn namespace_matches(state: &State, alloc: usize, mine: &[usize], probes: &[BackingProbe]) -> bool {
    namespace(state, alloc) == mine
        && mine.iter().all(|raw| match (state.backings.get(raw), probes.iter().find(|probe| probe.raw == *raw)) {
            (None, None) => true,
            (Some(backing), Some(probe)) => probe.matches(backing),
            _ => false,
        })
}

fn reserve_reset(state: &mut State, alloc: usize) -> Option<u64> {
    if state.resetting.contains_key(&alloc) {
        return None;
    }
    state.next_reset_generation = state.next_reset_generation.wrapping_add(1).max(1);
    let token = state.next_reset_generation;
    state.resetting.insert(alloc, token);
    Some(token)
}

fn cancel_reset(state: &mut State, alloc: usize, token: u64) {
    if state.resetting.get(&alloc) == Some(&token) {
        state.resetting.remove(&alloc);
    }
}

fn run_reset(raw: *mut c_void, reset: impl FnOnce(*mut c_void) -> HRESULT) -> HRESULT {
    reset(raw)
}

#[cfg(test)]
unsafe fn backing_free_for_test(backing: &Backing) -> bool { BackingProbe::new(0, backing).free() }

/// Remove completion caches for a retired queue before its raw address can be reused. This is
/// called only after its retirement mark completes; every removed COM fence drops unlocked.
pub(super) fn forget_queue(id: super::present::QueueId) {
    let queue = id.raw();
    title_fifo_leases().write().unwrap_or_else(|e| e.into_inner()).remove(&queue);
    let (marker, gone) = {
        let mut state = STATE.lock().unwrap();
        let Some(state) = state.as_mut() else { return };
        let mut gone = Vec::new();
        let marker = state.fences.remove(&queue);
        for backing in state.backings.values_mut() {
            if let Some((fence, _)) = backing.marks.remove(&queue) {
                gone.push(fence);
            }
        }
        let lists: Vec<_> = state.last_submit.iter().filter_map(|(&list, submit)| (submit.queue == queue).then_some(list)).collect();
        for list in lists {
            if let Some(submit) = state.last_submit.remove(&list) {
                gone.push(submit.fence);
            }
        }
        (marker, gone)
    };
    drop(marker);
    drop(gone);
}

pub(super) fn release_with_probe(
    add_ref: impl FnOnce(),
    mut release: impl FnMut() -> u32,
    retain_probe: impl FnOnce() -> bool,
) -> (u32, bool) {
    add_ref();
    let after_caller = release();
    if after_caller == 1 && retain_probe() { (0, true) } else { (release(), false) }
}

/// Transfer the caller's temporary AddRef probe into pool ownership when releasing `raw` would
/// otherwise destroy an allocator that still owns recordings or unretired GPU work.
pub(super) unsafe fn retain_release_probe(raw: *mut c_void) -> bool {
    let key = raw as usize;
    loop {
        let probe = {
            let g = STATE.lock().unwrap();
            let Some(backing) = g.as_ref().and_then(|s| s.backings.get(&key)) else { return false };
            if backing.release_owner.is_some() { return false }
            BackingProbe::new(key, backing)
        };
        let free = probe.free();
        let mut g = STATE.lock().unwrap();
        let Some(backing) = g.as_mut().and_then(|s| s.backings.get_mut(&key)) else { return false };
        if backing.release_owner.is_some() {
            return false;
        }
        if backing.generation != probe.generation || !probe.matches(backing) {
            drop(g);
            continue;
        }
        if free {
            return false;
        }
        backing.release_owner = Some(ID3D12CommandAllocator::from_raw(raw));
        return true;
    }
}

/// Drop transferred Release probes only after leaving STATE: their hooked Release re-enters here.
pub(super) fn sweep_release_owners() {
    sweep_release_owners_with(super::real::release_retained_allocator, drop);
}

fn sweep_release_owners_with(
    mut release_transferred: impl FnMut(ID3D12CommandAllocator),
    mut release_made: impl FnMut(ID3D12CommandAllocator),
) {
    loop {
        let probes: Vec<_> = {
            let g = STATE.lock().unwrap();
            let Some(s) = g.as_ref() else { return };
            s.backings.iter().filter_map(|(&raw, backing)| backing.retire_when_free.then(|| BackingProbe::new(raw, backing))).collect()
        };
        let ready: Vec<_> = probes.into_iter().filter(|probe| unsafe { probe.free() }).collect();
        if ready.is_empty() { return }
        let removed = {
            let mut g = STATE.lock().unwrap();
            let Some(s) = g.as_mut() else { return };
            ready.iter().find_map(|probe| {
                s.backings.get(&probe.raw).is_some_and(|backing| probe.matches(backing)).then(|| probe.raw)
            }).and_then(|raw| s.backings.remove(&raw).map(|backing| (raw, backing)))
        };
        let Some((raw, mut backing)) = removed else { continue };
        let owner = backing.release_owner.take();
        drop(backing);
        super::real::dispatch_chain::allocator_reset(raw);
        super::console_list::allocator_reset(raw as *mut c_void);
        match owner {
            Some(owner) => release_transferred(owner),
            None => release_made(unsafe { ID3D12CommandAllocator::from_raw(raw as *mut c_void) }),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default)]
pub struct AllocatorSubmitStats {
    pub outer_execute_calls: u64,
    pub chunks: u64,
    pub multi_chunk_calls: u64,
    pub forced_wait_boundaries: u64,
    pub lists_marked: u64,
    /// Backing mark-map insertions, including overwrites when lists share a backing.
    pub backing_mark_writes: u64,
    pub signal_attempts: u64,
    pub signal_failures: u64,
    pub state_lock_wait_ns: u64,
    pub state_lock_hold_ns: u64,
}

struct SubmitCounters {
    outer_execute_calls: AtomicU64,
    chunks: AtomicU64,
    multi_chunk_calls: AtomicU64,
    forced_wait_boundaries: AtomicU64,
    lists_marked: AtomicU64,
    backing_mark_writes: AtomicU64,
    signal_attempts: AtomicU64,
    signal_failures: AtomicU64,
    state_lock_wait_ns: AtomicU64,
    state_lock_hold_ns: AtomicU64,
}

macro_rules! submit_counters {
    ($($name:ident),+ $(,)?) => {
        static SUBMIT: SubmitCounters = SubmitCounters { $($name: AtomicU64::new(0)),+ };

        pub fn submit_stats() -> AllocatorSubmitStats {
            AllocatorSubmitStats { $($name: SUBMIT.$name.load(Ordering::Relaxed)),+ }
        }
    };
}

submit_counters!(
    outer_execute_calls, chunks, multi_chunk_calls, forced_wait_boundaries,
    lists_marked, backing_mark_writes, signal_attempts, signal_failures,
    state_lock_wait_ns, state_lock_hold_ns,
);

/// Count UCL-owned extra PC command allocators (`raw != owner`) currently put aside across all
/// title allocators. Excludes each title's own allocator (`raw == owner`), which UCL never frees.
fn aside_spare_count_in(s: &State) -> usize {
    s.aside
        .iter()
        .map(|(&owner, aside)| aside.iter().filter(|&&raw| raw != owner).count())
        .sum()
}

/// Number of UCL-owned extra PC command allocators (`raw != owner`) currently put aside across
/// all title allocators.
pub(super) fn aside_count() -> usize {
    STATE.lock().unwrap().as_ref().map_or(0, aside_spare_count_in)
}

/// Cumulative count of idle put-aside pool-created PC allocators released back to the driver.
static TRIMMED_ASIDE: AtomicU64 = AtomicU64::new(0);

/// Default idle age (seconds) before releasing excess put-aside allocators during routine trims.
const DEFAULT_IDLE_SECS: u64 = 15;
/// Shorter idle age (seconds) under Wine where command allocators draw from the shared pool.
const WINE_IDLE_SECS: u64 = 5;
/// Default warm put-aside allocators retained per command-list type during routine trims.
const DEFAULT_KEEP_IDLE_PER_TYPE: usize = 8;
/// Tighter warm put-aside ring retained per command-list type under Wine.
const WINE_KEEP_IDLE_PER_TYPE: usize = 2;
/// Warm put-aside allocators retained per command-list type under hard VRAM pressure (capped by
/// `normal_keep`), avoiding frame-to-frame `CreateCommandAllocator` churn while draining bursts.
const HARD_KEEP_IDLE_PER_TYPE: usize = 1;
/// Minimum idle age before releasing excess put-aside allocators under hard VRAM pressure.
const HARD_IDLE_AGE: std::time::Duration = std::time::Duration::from_secs(2);
/// Minimum interval between routine (non-pressure) global aside trims (1.5 s so a 2 s background
/// sampler never skips alternate ticks due to timer jitter).
const NORMAL_TRIM_INTERVAL: std::time::Duration = std::time::Duration::from_millis(1500);
/// Upper bound on native `ID3D12CommandAllocator::Release` calls per trim pass.
const MAX_TRIM_PER_PASS: usize = 64;

/// Opt-out parser for `UCL_ALLOC_POOL_RECLAIM` (default ON).
///
/// Releases GPU-completed, idle, pool-created put-aside `ID3D12CommandAllocator`s past their idle
/// age and per-type warm-keep ring so the driver frees high-water per-allocator GPU pushbuffers
/// (`LOCAL`) and CPU templates (`other` commit) that `Reset` never shrinks. Set
/// `UCL_ALLOC_POOL_RECLAIM=0` (`false`/`off`) to opt out.
fn parse_reclaim_enabled(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        _ => true,
    }
}

/// Whether releasing idle put-aside pool-created PC allocators is enabled (default ON; opt out
/// with `UCL_ALLOC_POOL_RECLAIM=0`/`false`/`off`).
fn reclaim_aside_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_reclaim_enabled(std::env::var("UCL_ALLOC_POOL_RECLAIM").ok().as_deref());
        if !on {
            crate::xlog_info!(
                "D3D12.X: UCL_ALLOC_POOL_RECLAIM=0 - idle put-aside PC command allocator reclaim disabled"
            );
        }
        on
    })
}

fn parse_idle_secs_for(raw: Option<&str>, under_wine: bool) -> u64 {
    let default = if under_wine { WINE_IDLE_SECS } else { DEFAULT_IDLE_SECS };
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
        .clamp(1, 300)
}

#[cfg_attr(not(test), allow(dead_code))]
fn parse_idle_secs(raw: Option<&str>) -> u64 {
    parse_idle_secs_for(raw, false)
}

fn idle_secs() -> u64 {
    static SECS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SECS.get_or_init(|| {
        parse_idle_secs_for(
            std::env::var("UCL_ALLOC_POOL_IDLE_SECS").ok().as_deref(),
            crate::util::under_wine(),
        )
    })
}

fn parse_keep_idle_per_type_for(raw: Option<&str>, under_wine: bool) -> usize {
    let default = if under_wine { WINE_KEEP_IDLE_PER_TYPE } else { DEFAULT_KEEP_IDLE_PER_TYPE };
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
        .clamp(0, 256)
}

#[cfg_attr(not(test), allow(dead_code))]
fn parse_keep_idle_per_type(raw: Option<&str>) -> usize {
    parse_keep_idle_per_type_for(raw, false)
}

fn keep_idle_per_type() -> usize {
    static KEEP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        parse_keep_idle_per_type_for(
            std::env::var("UCL_ALLOC_POOL_KEEP_IDLE").ok().as_deref(),
            crate::util::under_wine(),
        )
    })
}

const fn effective_hard_trim(
    hard: bool,
    host_phys_low: bool,
    dmem: super::governor::Level,
) -> bool {
    use super::governor::Level;
    hard || host_phys_low || matches!(dmem, Level::Soft | Level::Hard | Level::Critical)
}

fn aside_trim_policy(hard: bool, normal_keep: usize, normal_idle_secs: u64) -> (usize, std::time::Duration, usize) {
    let normal_idle = std::time::Duration::from_secs(normal_idle_secs);
    if hard {
        (normal_keep.min(HARD_KEEP_IDLE_PER_TYPE), HARD_IDLE_AGE.min(normal_idle), MAX_TRIM_PER_PASS)
    } else {
        (normal_keep, normal_idle, MAX_TRIM_PER_PASS)
    }
}

#[derive(Clone, Copy, Debug)]
struct TrimCandidate {
    owner: usize,
    raw: usize,
    ty: i32,
    idle_since: std::time::Instant,
}

/// Choose idle pool-created put-aside allocators to release: keep the `keep_per_type` most
/// recently used spares warm per command-list type, select older excess spares whose idle age is
/// at least `min_idle`, and release oldest-first up to `max_release`.
fn select_idle_aside_to_trim(
    candidates: &[TrimCandidate],
    now: std::time::Instant,
    keep_per_type: usize,
    min_idle: std::time::Duration,
    max_release: usize,
) -> Vec<(usize, usize)> {
    if candidates.is_empty() || max_release == 0 {
        return Vec::new();
    }
    let mut by_type: HashMap<i32, Vec<&TrimCandidate>> = HashMap::new();
    for c in candidates {
        by_type.entry(c.ty).or_default().push(c);
    }
    let mut excess: Vec<&TrimCandidate> = Vec::new();
    for group in by_type.values_mut() {
        group.sort_unstable_by_key(|c| (c.idle_since, c.raw));
        let drop_n = group.len().saturating_sub(keep_per_type);
        for &c in &group[..drop_n] {
            if now.saturating_duration_since(c.idle_since) >= min_idle {
                excess.push(c);
            }
        }
    }
    excess.sort_unstable_by_key(|c| (c.idle_since, c.raw));
    excess.truncate(max_release);
    excess.into_iter().map(|c| (c.owner, c.raw)).collect()
}

/// Lock-free throttle gate for routine (non-pressure) global idle-aside trims.
///
/// `last_ms` stores `elapsed_ms + 1` from a monotonic epoch (`0` = never trimmed).
fn try_claim_normal_trim_slot(last_ms: &AtomicU64, now_ms: u64, interval_ms: u64) -> bool {
    let prev = last_ms.load(Ordering::Relaxed);
    if prev != 0 && now_ms.saturating_sub(prev) < interval_ms {
        return false;
    }
    last_ms
        .compare_exchange(prev, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
}

/// Release GPU-completed, idle, pool-created (`raw != owner`) put-aside `ID3D12CommandAllocator`s
/// so NVIDIA frees their high-water per-allocator GPU pushbuffer (LOCAL) and CPU template
/// (NON-LOCAL) memory that `ID3D12CommandAllocator::Reset` never shrinks.
///
/// Never holds `STATE` across fence queries, `allocator_reset`, or COM `Release`.
pub(super) unsafe fn trim_idle_aside(hard: bool) -> usize {
    if !enabled() || !reclaim_aside_enabled() {
        return 0;
    }
    let now = std::time::Instant::now();
    if !hard {
        static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
        static LAST_MS: AtomicU64 = AtomicU64::new(0);
        let epoch = *EPOCH.get_or_init(|| now);
        let now_ms = now.saturating_duration_since(epoch).as_millis() as u64 + 1;
        let interval_ms = NORMAL_TRIM_INTERVAL.as_millis() as u64;
        if !try_claim_normal_trim_slot(&LAST_MS, now_ms, interval_ms) {
            return 0;
        }
    }
    let policy_hard = effective_hard_trim(hard, super::vram::host_phys_low(), super::governor::level());
    let (keep_per_type, min_idle, max_release) = aside_trim_policy(policy_hard, keep_idle_per_type(), idle_secs());
    let freed = trim_idle_aside_with(
        now,
        keep_per_type,
        min_idle,
        max_release,
        |probe| probe.free(),
        |raw| {
            super::real::dispatch_chain::allocator_reset(raw);
            super::console_list::allocator_reset(raw as *mut c_void);
            drop(ID3D12CommandAllocator::from_raw(raw as *mut c_void));
        },
    );
    if freed > 0 {
        let total = TRIMMED_ASIDE.fetch_add(freed as u64, Ordering::Relaxed) + freed as u64;
        if total <= 8 || total.is_power_of_two() || hard {
            crate::xlog_info!(
                "D3D12.X: released {freed} idle put-aside PC command allocator(s) ({total} total, {} remaining aside; hard={hard})",
                aside_count()
            );
        }
    }
    freed
}

fn collect_trim_probes_in(s: &State) -> Vec<(usize, usize, i32, BackingProbe)> {
    let mut out = Vec::new();
    for (&owner, aside) in &s.aside {
        if s.resetting.contains_key(&owner) {
            continue;
        }
        let cur = s.cur.get(&owner).copied();
        let ty = s.types.get(&owner).copied().unwrap_or(0);
        for &raw in aside {
            // Never release the title's own allocator (`raw == owner`) or active `cur`.
            if raw == owner || cur == Some(raw) {
                continue;
            }
            let Some(backing) = s.backings.get(&raw) else { continue };
            if !backing.users.is_empty()
                || backing.submit_pins != 0
                || backing.release_owner.is_some()
                || backing.retire_when_free
            {
                continue;
            }
            out.push((owner, raw, ty, BackingProbe::new(raw, backing)));
        }
    }
    out
}

fn detach_trimmed_aside_in(
    s: &mut State,
    free_probes: &[(usize, usize, i32, BackingProbe)],
    now: std::time::Instant,
    keep_per_type: usize,
    min_idle: std::time::Duration,
    max_release: usize,
) -> Vec<(usize, Backing)> {
    let mut eligible = Vec::new();
    for (owner, raw, ty, probe) in free_probes {
        if s.resetting.contains_key(owner)
            || s.cur.get(owner).copied() == Some(*raw)
            || *raw == *owner
            || s.aside.get(owner).is_none_or(|a| !a.contains(raw))
        {
            continue;
        }
        let Some(backing) = s.backings.get_mut(raw) else { continue };
        if !probe.matches(backing) || backing.release_owner.is_some() || backing.retire_when_free {
            continue;
        }
        let idle_since = *backing.idle_since.get_or_insert(now);
        eligible.push(TrimCandidate { owner: *owner, raw: *raw, ty: *ty, idle_since });
    }
    let chosen = select_idle_aside_to_trim(&eligible, now, keep_per_type, min_idle, max_release);
    let mut detached = Vec::with_capacity(chosen.len());
    for (owner, raw) in chosen {
        if let Some(aside) = s.aside.get_mut(&owner) {
            if let Some(pos) = aside.iter().position(|&r| r == raw) {
                aside.remove(pos);
            }
            if aside.is_empty() {
                s.aside.remove(&owner);
            }
        }
        if let Some(backing) = s.backings.remove(&raw) {
            detached.push((raw, backing));
        }
    }
    detached
}

fn trim_idle_aside_with(
    now: std::time::Instant,
    keep_per_type: usize,
    min_idle: std::time::Duration,
    max_release: usize,
    mut is_free: impl FnMut(&BackingProbe) -> bool,
    mut release_backing: impl FnMut(usize),
) -> usize {
    let probes = {
        let g = STATE.lock().unwrap();
        let Some(s) = g.as_ref() else { return 0 };
        collect_trim_probes_in(s)
    };
    if probes.is_empty() {
        return 0;
    }
    let free_probes: Vec<_> = probes.into_iter().filter(|(_, _, _, probe)| is_free(probe)).collect();
    if free_probes.is_empty() {
        return 0;
    }
    let detached = {
        let mut g = STATE.lock().unwrap();
        let Some(s) = g.as_mut() else { return 0 };
        detach_trimmed_aside_in(s, &free_probes, now, keep_per_type, min_idle, max_release)
    };
    let count = detached.len();
    for (raw, backing) in detached {
        drop(backing);
        release_backing(raw);
    }
    count
}

fn add_duration(counter: &AtomicU64, elapsed: std::time::Duration) {
    counter.fetch_add(elapsed.as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
}

struct SubmitStateGuard<'a> {
    guard: MutexGuard<'a, Option<State>>,
    held: std::time::Instant,
}

impl Deref for SubmitStateGuard<'_> {
    type Target = Option<State>;
    fn deref(&self) -> &Self::Target { &self.guard }
}

impl DerefMut for SubmitStateGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target { &mut self.guard }
}

impl Drop for SubmitStateGuard<'_> {
    fn drop(&mut self) {
        add_duration(&SUBMIT.state_lock_hold_ns, self.held.elapsed());
    }
}

fn lock_for_submit() -> SubmitStateGuard<'static> {
    let waiting = std::time::Instant::now();
    let guard = STATE.lock().unwrap();
    add_duration(&SUBMIT.state_lock_wait_ns, waiting.elapsed());
    SubmitStateGuard { guard, held: std::time::Instant::now() }
}

pub fn note_execute_call(chunks: usize) {
    let (multi_chunk, boundaries) = execute_topology(chunks);
    SUBMIT.outer_execute_calls.fetch_add(1, Ordering::Relaxed);
    SUBMIT.chunks.fetch_add(chunks as u64, Ordering::Relaxed);
    SUBMIT.multi_chunk_calls.fetch_add(multi_chunk, Ordering::Relaxed);
    SUBMIT.forced_wait_boundaries.fetch_add(boundaries, Ordering::Relaxed);
}

fn execute_topology(chunks: usize) -> (u64, u64) {
    ((chunks > 1) as u64, chunks.saturating_sub(1) as u64)
}

#[derive(Clone, Copy)]
struct SubmitEntry {
    list: usize,
    backing: Option<usize>,
    recording: u64,
    lifetime: u64,
}

/// A fail-closed reservation made before native ExecuteCommandLists. Dropping it before
/// `execution_possible` releases the reservation because no GPU work can refer to it yet.
#[must_use]
pub(super) struct BeginSubmit {
    entries: Vec<SubmitEntry>,
}

/// A reservation armed immediately before native execution. Once armed, execution may begin at
/// any point, so dropping it before `finish` deliberately leaves its allocator and lists pinned.
#[must_use]
pub(super) struct PendingSubmit {
    entries: Vec<SubmitEntry>,
}

/// Exact queue progress after a native submission. Keeping the fence owner makes this receipt
/// independent of a command queue raw address being released and reused for another generation.
#[derive(Clone)]
#[allow(dead_code)] // consumed by the later opt-in generation-pin stage
pub(super) struct SubmissionReceipt {
    marker: Arc<QueueFence>,
    value: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SubmissionReceiptStatus {
    Pending,
    Complete,
    DeviceLost,
}

#[allow(dead_code)] // consumed by the later opt-in generation-pin stage
impl SubmissionReceipt {
    /// Exact queue-marker generation. The retained `Arc` prevents pointer reuse while a
    /// retirement sweep observes this identity.
    pub(super) fn fence_identity(&self) -> usize {
        Arc::as_ptr(&self.marker) as usize
    }

    pub(super) fn completed_value(&self) -> u64 {
        unsafe { super::real::fence_completed(&self.marker.fence) }
    }

    pub(super) fn target_value(&self) -> u64 {
        self.value
    }

    /// Exact state of the native submission represented by this receipt. D3D12 fences return
    /// `u64::MAX` after device removal; that sentinel is not successful completion.
    pub(super) fn status(&self) -> SubmissionReceiptStatus {
        match self.completed_value() {
            u64::MAX => SubmissionReceiptStatus::DeviceLost,
            completed if completed >= self.value => SubmissionReceiptStatus::Complete,
            _ => SubmissionReceiptStatus::Pending,
        }
    }

    /// Whether resources protected by this receipt may be retired. Device loss ends their GPU
    /// use even though diagnostics must not report it as successful submission completion.
    pub(super) fn is_complete(&self) -> bool {
        self.completed_value() >= self.value
    }

    /// Block until this receipt completes (or the device is lost) or `deadline` elapses, using
    /// `ID3D12Fence::SetEventOnCompletion` instead of sleep-polling.
    pub(super) fn wait_until(&self, deadline: std::time::Instant) -> bool {
        if self.is_complete() {
            return true;
        }
        #[cfg(test)]
        if self.marker.is_test_fake {
            while !self.is_complete() {
                if std::time::Instant::now() >= deadline {
                    return false;
                }
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
            return true;
        }
        let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
            return self.is_complete();
        };
        if rem.is_zero() {
            return self.is_complete();
        }
        unsafe {
            let Ok(ev) = windows::Win32::System::Threading::CreateEventW(None, false, false, None) else {
                while !self.is_complete() {
                    if std::time::Instant::now() >= deadline {
                        return false;
                    }
                    std::thread::sleep(std::time::Duration::from_micros(250));
                }
                return true;
            };
            struct CloseEvent(windows::Win32::Foundation::HANDLE);
            impl Drop for CloseEvent {
                fn drop(&mut self) {
                    unsafe {
                        let _ = windows::Win32::Foundation::CloseHandle(self.0);
                    }
                }
            }
            let _guard = CloseEvent(ev);
            if self.marker.fence.SetEventOnCompletion(self.value, ev).is_err() {
                return self.is_complete();
            }
            if self.is_complete() {
                return true;
            }
            let ms = rem.as_millis().clamp(1, (u32::MAX - 1) as u128) as u32;
            let _wait_stall = crate::stall::span(crate::stall::StallKind::GpuWait);
            let _ = windows::Win32::System::Threading::WaitForSingleObject(ev, ms);
            self.is_complete()
        }
    }
}

/// Wait until every `SubmissionReceipt` in `receipts` completes (or device is lost) before
/// `deadline`, collapsing multiple receipts on the same queue fence to their highest target value.
pub(super) fn wait_all_receipts_until(receipts: &[SubmissionReceipt], deadline: std::time::Instant) -> bool {
    let mut highest: Vec<&SubmissionReceipt> = Vec::new();
    for r in receipts {
        if r.is_complete() {
            continue;
        }
        let id = r.fence_identity();
        if let Some(slot) = highest.iter_mut().find(|cur| cur.fence_identity() == id) {
            if r.target_value() > slot.target_value() {
                *slot = r;
            }
        } else {
            highest.push(r);
        }
    }
    for r in highest {
        if !r.wait_until(deadline) {
            return false;
        }
    }
    true
}

/// Best-effort exact queue progress for diagnostics that own no submitted resources. The caller
/// must already hold the queue's ordered turn. Failure leaves the sample untracked and does not
/// poison a [`SubmissionGate`] or change later title submission behavior.
pub(super) unsafe fn try_timing_receipt(queue: *mut c_void) -> Option<SubmissionReceipt> {
    PendingSubmit { entries: Vec::new() }.finish_receipted(queue)
}

#[cfg(test)]
pub(super) fn submission_receipt_for_test(completed: u64, value: u64) -> (SubmissionReceipt, &'static AtomicU64) {
    use std::mem::{offset_of, size_of};
    use std::sync::atomic::AtomicU32;

    #[repr(C)]
    struct Fence { vtable: *const usize, completed: AtomicU64, refs: AtomicU32 }
    unsafe extern "system" fn get_completed(this: *mut c_void) -> u64 {
        (*(this as *mut Fence)).completed.load(Ordering::Acquire)
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *mut Fence)).refs.fetch_add(1, Ordering::Relaxed) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        (*(this as *mut Fence)).refs.fetch_sub(1, Ordering::Relaxed) - 1
    }
    extern "system" fn unexpected() { panic!("unexpected test fence call") }

    let mut vtable = vec![unexpected as usize; size_of::<ID3D12Fence_Vtbl>() / size_of::<usize>()].into_boxed_slice();
    vtable[offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / size_of::<usize>()] = get_completed as usize;
    vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.AddRef) / size_of::<usize>()] = add_ref as usize;
    vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.Release) / size_of::<usize>()] = release as usize;
    let vtable = Box::leak(vtable);
    let object = Box::leak(Box::new(Fence {
        vtable: vtable.as_ptr(), completed: AtomicU64::new(completed), refs: AtomicU32::new(1),
    }));
    let object = object as *mut Fence;
    let completed = unsafe { &(*object).completed };
    let fence = unsafe { ID3D12Fence::from_raw(object.cast()) };
    let marker = Arc::new(QueueFence { fence, next_value: AtomicU64::new(0), is_test_fake: true });
    (SubmissionReceipt { marker, value }, completed)
}

/// Result of a receipt-requesting submission. Once execution begins, failure to mark it cannot
/// be turned back into `NotExecuted`: callers must retain dependent objects indefinitely.
#[allow(dead_code)] // consumed by the later opt-in generation-pin stage
pub(super) enum ReceiptedSubmission {
    NotExecuted,
    /// `prepare` reported `ResubmitWaitOutcome::Pending`: nothing was armed, executed, or
    /// retired, and the gate remains usable so the caller can release locks and retry.
    Pending,
    Executed(SubmissionReceipt),
    ExecutedUntracked,
}

/// Outcome of checking or waiting for prior GPU submissions of a command-list batch before
/// arming and executing a new submission of those lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ResubmitWaitOutcome {
    /// Every prior submission of the batch has completed and each list's `(lifetime, recording)`
    /// still matches the snapshot: safe to arm and execute.
    Ready,
    /// At least one list still has an in-flight previous submission after the bounded wait slice
    /// (or a concurrent submission published a newer `last_submit` while unlocked): MUST NOT arm,
    /// execute, or retire yet; release locks and wait/retry cleanly in order.
    Pending,
    /// The D3D12 device was removed (`fence_completed == u64::MAX` or device removed reason != 0)
    /// or at least one list's `(lifetime, recording)` was invalidated (forgotten/reset/re-recorded):
    /// abort cleanly without arming, executing, or retiring stale work.
    Removed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ListIdentity {
    list: usize,
    lifetime: Option<u64>,
    recording: u64,
}

/// Tracks one chunk submission's captured `(list, lifetime, recording)` identities across
/// `Pending` retries and ensures diagnostic resubmit logging runs at most once per chunk.
#[derive(Default)]
pub(super) struct ResubmitSession {
    identities: Option<Vec<ListIdentity>>,
    resubmit_noted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
struct ResubmitWaitReport {
    outcome: ResubmitWaitOutcome,
    waited: usize,
    late: usize,
}

fn stamp_idle_if_unused(backing: &mut Backing) {
    if backing.users.is_empty() && backing.submit_pins == 0 {
        backing.idle_since.get_or_insert_with(std::time::Instant::now);
    }
}

fn release_submit_pins(s: &mut State, entries: &[SubmitEntry]) {
    for entry in entries {
        let key = (entry.list, entry.lifetime);
        if let Some(n) = s.submit_pins.get_mut(&key) {
            *n -= 1;
            if *n == 0 {
                s.submit_pins.remove(&key);
            }
        }
        if let Some(backing) = entry.backing.and_then(|b| s.backings.get_mut(&b)) {
            backing.submit_pins = backing.submit_pins.saturating_sub(1);
            stamp_idle_if_unused(backing);
        }
    }
}

fn record_submit(s: &mut State, entries: &[SubmitEntry], queue: usize, fence: &ID3D12Fence, value: u64) -> (u64, Vec<ID3D12Fence>) {
    let mut backing_mark_writes = 0;
    let mut replaced = Vec::new();
    for entry in entries {
        if let Some(backing) = entry.backing {
            backing_mark_writes += 1;
            let backing = backing_mut(s, backing);
            backing.already_reset = false;
            backing.idle_since = None;
            if let Some((old, _)) = backing.marks.insert(queue, (fence.clone(), value)) {
                replaced.push(old);
            }
        }
        if s.list_lifetimes.get(&entry.list) == Some(&entry.lifetime) {
            if let Some(old) = s.last_submit.insert(
                entry.list,
                LastSubmit { queue, fence: fence.clone(), value, recording: entry.recording },
            ) {
                replaced.push(old.fence);
            }
        }
    }
    release_submit_pins(s, entries);
    (backing_mark_writes, replaced)
}

/// Capture and pin the exact backing and recording that a native submit will execute. The caller
/// must keep this token until it knows ExecuteCommandLists cannot have run, or convert it with
/// `execution_possible` immediately before making the native call.
pub(super) fn begin_submit(lists: &[*mut c_void]) -> Option<BeginSubmit> {
    // Poll before reserving any new work, outside the two-pass / shared scratch submit
    // callbacks. A lost signal can keep a submit pinned indefinitely.
    static POLLS: AtomicUsize = AtomicUsize::new(0);
    if OWN_WAITING.load(Ordering::Acquire) && POLLS.fetch_add(1, Ordering::Relaxed) % 16 == 0 {
        sweep_own_allocators();
    }
    sweep_release_owners();
    if !enabled() {
        return Some(BeginSubmit { entries: Vec::new() });
    }
    let mut entries = Vec::new();
    entries.try_reserve(lists.len()).ok()?;
    let mut g = STATE.lock().unwrap();
    let s = global_state(&mut g);
    s.list_lifetimes.try_reserve(lists.len()).ok()?;
    s.submit_pins.try_reserve(lists.len()).ok()?;
    for &list in lists {
        let list = list as usize;
        if entries.iter().any(|entry: &SubmitEntry| entry.list == list) {
            continue;
        }
        let lifetime = match s.list_lifetimes.get(&list) {
            Some(&lifetime) => lifetime,
            None => {
                s.next_list_lifetime = s.next_list_lifetime.wrapping_add(1).max(1);
                s.list_lifetimes.insert(list, s.next_list_lifetime);
                s.next_list_lifetime
            }
        };
        entries.push(SubmitEntry {
            list,
            backing: s.of_list.get(&list).copied(),
            recording: s.recordings.get(&list).copied().unwrap_or(0),
            lifetime,
        });
    }
    for entry in &entries {
        *s.submit_pins.entry((entry.list, entry.lifetime)).or_default() += 1;
        if let Some(backing) = entry.backing {
            let b = s.backings.get_mut(&backing).unwrap();
            b.submit_pins += 1;
            b.idle_since = None;
        }
    }
    Some(BeginSubmit { entries })
}

impl BeginSubmit {
    /// Arm immediately before calling native ExecuteCommandLists. From this point onward, any
    /// unwind, drop, or completion-mark failure must retain the reservation permanently.
    pub(super) fn execution_possible(mut self) -> PendingSubmit {
        PendingSubmit { entries: std::mem::take(&mut self.entries) }
    }
}

impl Drop for BeginSubmit {
    fn drop(&mut self) {
        if !self.entries.is_empty() {
            let mut g = STATE.lock().unwrap();
            if let Some(s) = g.as_mut() {
                release_submit_pins(s, &self.entries);
            }
            drop(g);
            sweep_release_owners();
        }
    }
}

#[cfg(test)]
thread_local! {
    static FAIL_NEXT_SIGNAL_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Inject a one-shot signal failure on the calling thread's next `SubmissionGate` submit mark.
#[cfg(test)]
pub(super) fn fail_next_signal_for_test() {
    FAIL_NEXT_SIGNAL_FOR_TEST.with(|f| f.set(true));
}

impl PendingSubmit {
    /// `finish_marked` without the mark (`false`: all reservations stay pinned).
    #[cfg(test)]
    pub(super) unsafe fn finish(self, queue: *mut c_void) -> bool {
        self.finish_marked(queue).is_ok()
    }

    /// Associate the captured submit with the queue's existing retirement fence (`Err`: all
    /// reservations stay pinned, execution may have happened but cannot be retired), with the
    /// queue fence/value the submit was marked with (`Ok(None)`: nothing to
    /// mark, allocator swapping is off) for the two-pass buffers of the lists (`bind`).
    unsafe fn finish_marked(self, queue: *mut c_void) -> Result<Option<SubmissionReceipt>, ()> {
        if self.entries.is_empty() {
            return Ok(None);
        }
        let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return Err(()) };
        let key = queue as usize;
        super::queue_submit::with(key, || self.finish_with_queue_ops_marked(
            key,
            || {
                let mut dev: Option<ID3D12Device> = None;
                q.GetDevice(&mut dev).ok()?;
                dev?.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok()
            },
            |fence, value| {
                #[cfg(test)]
                if FAIL_NEXT_SIGNAL_FOR_TEST.with(|f| f.replace(false)) {
                    return false;
                }
                super::real::native_queue_signal(q, fence, value).is_ok()
            },
        ))
    }

    /// Mark a submission and return its exact queue fence/value. Unlike `finish`, this also makes
    /// a marker when allocator swapping is disabled and therefore `entries` is empty.
    #[allow(dead_code)] // consumed through `submit_receipted` by the later generation-pin stage
    unsafe fn finish_receipted(self, queue: *mut c_void) -> Option<SubmissionReceipt> {
        let q = ID3D12CommandQueue::from_raw_borrowed(&queue)?;
        let key = queue as usize;
        super::queue_submit::with(key, || self.finish_with_queue_ops_receipted(
            key,
            || {
                let mut dev: Option<ID3D12Device> = None;
                q.GetDevice(&mut dev).ok()?;
                dev?.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok()
            },
            |fence, value| {
                #[cfg(test)]
                if FAIL_NEXT_SIGNAL_FOR_TEST.with(|f| f.replace(false)) {
                    return false;
                }
                super::real::native_queue_signal(q, fence, value).is_ok()
            },
        ))
    }

    /// The queue turn excludes another thread while the state lock is released around driver
    /// calls. An `Arc` keeps the exact marker alive; replacement means the queue generation was
    /// invalidated, so the submitted work deliberately remains pinned.
    #[cfg(test)]
    fn finish_with_queue_ops(
        self,
        key: usize,
        create: impl FnOnce() -> Option<ID3D12Fence>,
        signal: impl FnOnce(&ID3D12Fence, u64) -> bool,
    ) -> bool {
        self.finish_with_queue_ops_marked(key, create, signal).is_ok()
    }

    fn finish_with_queue_ops_marked(
        self,
        key: usize,
        create: impl FnOnce() -> Option<ID3D12Fence>,
        signal: impl FnOnce(&ID3D12Fence, u64) -> bool,
    ) -> Result<Option<SubmissionReceipt>, ()> {
        if self.entries.is_empty() {
            return Ok(None);
        }
        self.finish_with_queue_ops_inner(key, create, signal).map(Some).ok_or(())
    }

    #[allow(dead_code)] // production consumer lands with the generation-pin stage
    fn finish_with_queue_ops_receipted(
        self,
        key: usize,
        create: impl FnOnce() -> Option<ID3D12Fence>,
        signal: impl FnOnce(&ID3D12Fence, u64) -> bool,
    ) -> Option<SubmissionReceipt> {
        // `begin_submit` intentionally does not initialize allocator state when swapping is off;
        // a requested receipt still needs the shared queue-generation marker namespace.
        if self.entries.is_empty() {
            global_state(&mut STATE.lock().unwrap());
        }
        self.finish_with_queue_ops_inner(key, create, signal)
    }

    fn finish_with_queue_ops_inner(
        mut self,
        key: usize,
        create: impl FnOnce() -> Option<ID3D12Fence>,
        signal: impl FnOnce(&ID3D12Fence, u64) -> bool,
    ) -> Option<SubmissionReceipt> {
        let marker = {
            let g = lock_for_submit();
            let s = g.as_ref()?;
            s.fences.get(&key).cloned()
        };
        let marker = match marker {
            Some(marker) => marker,
            None => {
                let fence = create()?;
                let made = Arc::new(QueueFence::new(fence));
                let mut g = lock_for_submit();
                let s = g.as_mut()?;
                let (marker, unused) = match s.fences.entry(key) {
                    Entry::Occupied(entry) => (Arc::clone(entry.get()), Some(made)),
                    Entry::Vacant(entry) => {
                        let marker = Arc::clone(&made);
                        entry.insert(made);
                        (marker, None)
                    }
                };
                drop(g);
                drop(unused);
                marker
            }
        };
        // Reserve before entering the driver. The queue lease excludes another thread, while an
        // atomic reservation lets intentional same-thread re-entry take a distinct later value.
        // A failed Signal burns its value; its submit remains pinned and a gap is harmless.
        let Ok(value) = marker.next_value.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1)) else {
            return None;
        };
        let value = value + 1;
        SUBMIT.signal_attempts.fetch_add(1, Ordering::Relaxed);
        if !signal(&marker.fence, value) {
            SUBMIT.signal_failures.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let fence = marker.fence.clone();
        let mut g = lock_for_submit();
        let s = g.as_mut()?;
        if s.fences.get(&key).is_none_or(|current| !Arc::ptr_eq(current, &marker)) {
            return None;
        }
        let (backing_mark_writes, replaced) = record_submit(s, &self.entries, key, &fence, value);
        SUBMIT.lists_marked.fetch_add(self.entries.len() as u64, Ordering::Relaxed);
        SUBMIT.backing_mark_writes.fetch_add(backing_mark_writes, Ordering::Relaxed);
        self.entries.clear();
        drop(g);
        drop(replaced);
        sweep_release_owners();
        Some(SubmissionReceipt { marker, value })
    }

    #[cfg(test)]
    fn finish_with_mark(mut self, queue: usize, fence: &ID3D12Fence, value: u64) {
        let mut g = STATE.lock().unwrap();
        let (_, replaced) = record_submit(g.as_mut().unwrap(), &self.entries, queue, fence, value);
        self.entries.clear();
        drop(g);
        drop(replaced);
    }
}

/// Single production submission sequence shared by `SubmissionGate::submit`, `submit_gated`,
/// `submit_receipted`, `submit_receipted_gated`, and the gate order unit tests: check `failed`,
/// reserve (`begin`), run `prepare`, and only when `prepare` returns `Ready` run `around`
/// wrapping the indivisible `arm -> execute -> finish` sequence. On `Pending`, `begin` drops
/// cleanly without setting `failed` so the caller may release locks and retry; on `Removed`,
/// `begin` drops cleanly and `failed` is set so later chunks abort without executing.
fn reserve_and_execute_with<B, P, R>(
    failed: &mut bool,
    begin: impl FnOnce() -> Option<B>,
    prepare: impl FnOnce() -> ResubmitWaitOutcome,
    arm: impl FnOnce(B) -> P,
    execute: impl FnOnce(),
    finish: impl FnOnce(P) -> R,
    around: impl FnOnce(&mut dyn FnMut() -> Option<R>),
) -> ResubmitWaitOutcome {
    if *failed {
        return ResubmitWaitOutcome::Removed;
    }
    let Some(begin) = begin() else {
        *failed = true;
        return ResubmitWaitOutcome::Removed;
    };
    match prepare() {
        ResubmitWaitOutcome::Ready => {}
        ResubmitWaitOutcome::Pending => {
            drop(begin);
            return ResubmitWaitOutcome::Pending;
        }
        ResubmitWaitOutcome::Removed => {
            drop(begin);
            *failed = true;
            return ResubmitWaitOutcome::Removed;
        }
    }
    let mut step = Some((begin, arm, execute, finish));
    around(&mut || {
        let (begin, arm, execute, finish) = step.take().expect("gate hook ran twice");
        let pending = arm(begin);
        execute();
        Some(finish(pending))
    });
    ResubmitWaitOutcome::Ready
}

/// `lists` were just submitted to `queue` (outside `STATE`): any unknown shared two-pass mark on
/// `queue` is replaced by the new mark, the two-pass buffers their recordings hold go with the
/// queue mark (`None`: unmarked – they fall back to allocator/age holding), and the queue's
/// finished indirect feedback is read (#2815, #2816).
unsafe fn two_pass_after_submit(queue: *mut c_void, lists: &[*mut c_void], mark: Option<&SubmissionReceipt>) {
    if queue.is_null() {
        return;
    }
    if let Some(r) = mark {
        super::bind::resolve_shared_unknown_mark(queue as usize, &r.marker.fence, r.value);
        super::real::dispatch_chain::resolve_shared_unknown_mark(queue as usize, &r.marker.fence, r.value);
    }
    if !lists.is_empty() {
        super::bind::two_pass_submitted(queue, mark.map(|r| &r.marker.fence), mark.map_or(0, |r| r.value), lists);
        super::real::dispatch_chain::submitted(queue, mark.map(|r| &r.marker.fence), mark.map_or(0, |r| r.value), lists);
    }
    super::bind::poll_two_pass_feedback(queue);
}

#[derive(Default)]
pub(super) struct SubmissionGate {
    failed: bool,
}

impl SubmissionGate {
    #[allow(clippy::too_many_arguments)]
    unsafe fn submit_inner(
        &mut self,
        queue: *mut c_void,
        lists: &[*mut c_void],
        shared_wait: Option<(std::time::Duration, &std::sync::atomic::AtomicU64, &std::sync::atomic::AtomicU64)>,
        prepare: impl FnOnce() -> ResubmitWaitOutcome,
        execute: impl FnOnce(),
        finish: impl FnOnce(PendingSubmit) -> Result<Option<SubmissionReceipt>, ()>,
    ) -> (ResubmitWaitOutcome, Option<Result<Option<SubmissionReceipt>, ()>>) {
        let mut mark_out: Option<Result<Option<SubmissionReceipt>, ()>> = None;
        let outcome = reserve_and_execute_with(
            &mut self.failed,
            || begin_submit(lists),
            prepare,
            BeginSubmit::execution_possible,
            execute,
            |pending| {
                let res = finish(pending);
                let hook_res = match &res {
                    Ok(m) => Ok(m.as_ref().map(|r| (r.marker.fence.clone(), r.value))),
                    Err(()) => Err(()),
                };
                mark_out = Some(res);
                hook_res
            },
            |run| {
                super::bind::with_shared_two_pass_submit_opt(queue, lists, shared_wait, || {
                    super::real::dispatch_chain::with_shared_scratch_submit(queue, lists, || {
                        run().expect("gate execute step ran")
                    })
                });
            },
        );
        if outcome != ResubmitWaitOutcome::Ready {
            return (outcome, None);
        }
        (ResubmitWaitOutcome::Ready, mark_out)
    }

    /// `prepare` runs before the reservation is armed and gates execution via
    /// [`ResubmitWaitOutcome`]; `execute` must contain only the native call.
    pub(super) unsafe fn submit_gated(
        &mut self,
        queue: *mut c_void,
        lists: &[*mut c_void],
        prepare: impl FnOnce() -> ResubmitWaitOutcome,
        execute: impl FnOnce(),
    ) -> ResubmitWaitOutcome {
        let (outcome, res) = self.submit_inner(queue, lists, None, prepare, execute, |p| p.finish_marked(queue));
        if outcome != ResubmitWaitOutcome::Ready {
            return outcome;
        }
        let mark = res.and_then(|r| r.ok()).flatten();
        two_pass_after_submit(queue, lists, mark.as_ref());
        ResubmitWaitOutcome::Ready
    }

    /// `prepare` runs before the reservation is armed; `execute` must contain only the native call.
    #[cfg(test)]
    pub(super) unsafe fn submit(
        &mut self,
        queue: *mut c_void,
        lists: &[*mut c_void],
        prepare: impl FnOnce(),
        execute: impl FnOnce(),
    ) -> bool {
        self.submit_gated(
            queue,
            lists,
            || {
                prepare();
                ResubmitWaitOutcome::Ready
            },
            execute,
        ) == ResubmitWaitOutcome::Ready
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn submit_with_shared_wait(
        &mut self,
        queue: *mut c_void,
        lists: &[*mut c_void],
        wait_limit: std::time::Duration,
        total_budget_us: &std::sync::atomic::AtomicU64,
        timeout_counter: &std::sync::atomic::AtomicU64,
        prepare: impl FnOnce(),
        execute: impl FnOnce(),
    ) -> bool {
        let (outcome, res) = self.submit_inner(
            queue,
            lists,
            Some((wait_limit, total_budget_us, timeout_counter)),
            || {
                prepare();
                ResubmitWaitOutcome::Ready
            },
            execute,
            |p| p.finish_marked(queue),
        );
        if outcome != ResubmitWaitOutcome::Ready {
            return false;
        }
        let mark = res.and_then(|r| r.ok()).flatten();
        two_pass_after_submit(queue, lists, mark.as_ref());
        true
    }

    /// Submit with resubmit gating and an exact retirement receipt.
    pub(super) unsafe fn submit_receipted_gated(
        &mut self,
        queue: *mut c_void,
        lists: &[*mut c_void],
        prepare: impl FnOnce() -> ResubmitWaitOutcome,
        execute: impl FnOnce(),
    ) -> ReceiptedSubmission {
        let (outcome, res) = self.submit_inner(
            queue,
            lists,
            None,
            prepare,
            execute,
            |p| p.finish_receipted(queue).map(Some).ok_or(()),
        );
        match outcome {
            ResubmitWaitOutcome::Pending => return ReceiptedSubmission::Pending,
            ResubmitWaitOutcome::Removed => return ReceiptedSubmission::NotExecuted,
            ResubmitWaitOutcome::Ready => {}
        }
        match res {
            Some(Ok(Some(receipt))) => {
                two_pass_after_submit(queue, lists, Some(&receipt));
                ReceiptedSubmission::Executed(receipt)
            }
            Some(Ok(None) | Err(())) | None => {
                self.failed = true;
                two_pass_after_submit(queue, lists, None);
                ReceiptedSubmission::ExecutedUntracked
            }
        }
    }

    /// Submit and request an exact retirement receipt. The existing `submit` path remains the
    /// zero-extra-marker path; this variant is for future resources that need queue-fenced pins.
    #[cfg(test)]
    pub(super) unsafe fn submit_receipted(
        &mut self,
        queue: *mut c_void,
        lists: &[*mut c_void],
        prepare: impl FnOnce(),
        execute: impl FnOnce(),
    ) -> ReceiptedSubmission {
        self.submit_receipted_gated(
            queue,
            lists,
            || {
                prepare();
                ResubmitWaitOutcome::Ready
            },
            execute,
        )
    }

    pub(super) fn mark_aborted(&mut self) {
        self.failed = true;
    }

    pub(super) fn failed(&self) -> bool {
        self.failed
    }
}

#[derive(Default)]
struct TitleFifoState {
    owner: Option<std::thread::ThreadId>,
    depth: usize,
}

#[derive(Default)]
struct TitleFifoLease {
    state: Mutex<TitleFifoState>,
    changed: Condvar,
}

struct TitleFifoGuard(Arc<TitleFifoLease>);

impl Drop for TitleFifoGuard {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        debug_assert_eq!(state.owner, Some(std::thread::current().id()));
        debug_assert!(state.depth > 0);
        state.depth -= 1;
        if state.depth == 0 {
            state.owner = None;
            self.0.changed.notify_one();
        }
    }
}

impl TitleFifoLease {
    fn enter(self: &Arc<Self>) -> TitleFifoGuard {
        let me = std::thread::current().id();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.owner.is_some_and(|owner| owner != me) {
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.owner = Some(me);
        state.depth += 1;
        drop(state);
        TitleFifoGuard(Arc::clone(self))
    }
}

fn title_fifo_leases() -> &'static RwLock<HashMap<usize, Arc<TitleFifoLease>>> {
    static LEASES: OnceLock<RwLock<HashMap<usize, Arc<TitleFifoLease>>>> = OnceLock::new();
    LEASES.get_or_init(|| RwLock::new(HashMap::new()))
}

fn title_fifo_lease(queue: usize) -> Arc<TitleFifoLease> {
    let existing = {
        title_fifo_leases()
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&queue)
            .cloned()
    };
    if let Some(lease) = existing {
        return lease;
    }
    let mut leases = title_fifo_leases().write().unwrap_or_else(|e| e.into_inner());
    Arc::clone(leases.entry(queue).or_default())
}

/// Serialize title-facing `ExecuteCommandLists` submissions per command queue in strict FIFO order
/// even while a waiting resubmit drops `queue_submit::with(queue)`.
///
/// Lock order: acquired ONLY by title `q_execute_command_lists`, strictly OUTSIDE `queue_submit`,
/// `sparse`, `title_textures`, and `alloc_pool::STATE`. Never acquired by internal `queue_submit`
/// callers, `q_signal_x`, `present`, or `deferred_queue`. Re-entrant on the same thread.
pub(super) fn with_title_queue_fifo<R>(queue: usize, f: impl FnOnce() -> R) -> R {
    if queue == 0 {
        return f();
    }
    let _guard = title_fifo_lease(queue).enter();
    f()
}

/// Coordinate one chunk's in-lease submission check and unlocked bounded resubmit waits with a
/// finite total wait ceiling (`max_wait`):
/// - Never holds `STATE` or the command-queue lease across GPU fence waits.
/// - Never dual-submits, arms, executes, or retires a list while its prior submit is still in flight.
/// - Preserves strict submission order: retries after fence completion with the exact captured
///   `(lifetime, recording)` identities, and aborts cleanly (`Removed`, 0 executions) on device
///   removal, lifetime/recording invalidation, or exhaustion of `max_wait`.
pub(super) fn run_resubmit_gated_chunk_with<R>(
    gate: &mut SubmissionGate,
    session: &mut ResubmitSession,
    max_wait: std::time::Duration,
    mut try_submit_in_lease: impl FnMut(&mut SubmissionGate, &mut ResubmitSession) -> (ResubmitWaitOutcome, Option<R>),
    mut wait_slice_unlocked: impl FnMut(&mut ResubmitSession, std::time::Duration) -> ResubmitWaitOutcome,
    mut on_pending_yield: impl FnMut(),
    mut on_max_wait_exceeded: impl FnMut(std::time::Duration),
) -> (bool, Option<R>) {
    let mut wait_started: Option<std::time::Instant> = None;
    loop {
        let (outcome, result) = try_submit_in_lease(gate, session);
        match outcome {
            ResubmitWaitOutcome::Ready => return (true, result),
            ResubmitWaitOutcome::Removed => {
                gate.mark_aborted();
                return (false, None);
            }
            ResubmitWaitOutcome::Pending => {
                let started = *wait_started.get_or_insert_with(std::time::Instant::now);
                loop {
                    let elapsed = started.elapsed();
                    let Some(remaining) = max_wait.checked_sub(elapsed).filter(|r| !r.is_zero()) else {
                        on_max_wait_exceeded(elapsed);
                        gate.mark_aborted();
                        return (false, None);
                    };
                    match wait_slice_unlocked(session, remaining) {
                        ResubmitWaitOutcome::Ready => break,
                        ResubmitWaitOutcome::Pending => {
                            let elapsed = started.elapsed();
                            if elapsed >= max_wait {
                                on_max_wait_exceeded(elapsed);
                                gate.mark_aborted();
                                return (false, None);
                            }
                            on_pending_yield();
                        }
                        ResubmitWaitOutcome::Removed => {
                            gate.mark_aborted();
                            return (false, None);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
pub(super) fn run_resubmit_gated_chunk<R>(
    gate: &mut SubmissionGate,
    max_wait: std::time::Duration,
    try_submit_in_lease: impl FnMut(&mut SubmissionGate, &mut ResubmitSession) -> (ResubmitWaitOutcome, Option<R>),
    wait_slice_unlocked: impl FnMut(&mut ResubmitSession, std::time::Duration) -> ResubmitWaitOutcome,
    on_pending_yield: impl FnMut(),
    on_max_wait_exceeded: impl FnMut(std::time::Duration),
) -> (bool, Option<R>) {
    let mut session = ResubmitSession::default();
    run_resubmit_gated_chunk_with(
        gate,
        &mut session,
        max_wait,
        try_submit_in_lease,
        wait_slice_unlocked,
        on_pending_yield,
        on_max_wait_exceeded,
    )
}

/// `UCL_ALLOC_SWAP=0` turns it off.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("UCL_ALLOC_SWAP").is_ok_and(|v| v.trim() == "0"))
}

fn move_list(s: &mut State, list: usize, backing: usize) {
    if let Some(old) = s.of_list.insert(list, backing) {
        if old != backing {
            if let Some(b) = s.backings.get_mut(&old) {
                b.users.remove(&list);
                stamp_idle_if_unused(b);
            }
        }
    }
    let backing = backing_mut(s, backing);
    backing.users.insert(list);
    backing.already_reset = false;
    backing.idle_since = None;
}

/// Detach a recording that is no longer in the title list's submission graph. Its object
/// lifetime, last submit and submit pins remain, so address reuse and GPU completion stay exact.
pub(super) fn retire_recording(list: usize) {
    let mut g = STATE.lock().unwrap();
    let Some(s) = g.as_mut() else { return };
    retire_recording_in(s, list);
    drop(g);
    sweep_release_owners();
}

fn retire_recording_in(s: &mut State, list: usize) {
    if let Some(backing) = s.of_list.remove(&list) {
        if let Some(backing) = s.backings.get_mut(&backing) {
            backing.users.remove(&list);
            stamp_idle_if_unused(backing);
        }
    }
}

/// The PC list's final Release ended its recording. Submitted work still holds the backing
/// through `marks`; removing the list must not remove those fences or the other users.
pub(super) fn forget_list(list: usize) {
    let mut g = STATE.lock().unwrap();
    let Some(s) = g.as_mut() else { return };
    let last_submit = s.last_submit.remove(&list);
    s.recordings.remove(&list);
    if let Some(lifetime) = s.list_lifetimes.remove(&list) {
        s.submit_pins.remove(&(list, lifetime));
    }
    if let Some(backing) = s.of_list.remove(&list) {
        if let Some(b) = s.backings.get_mut(&backing) {
            b.users.remove(&list);
            stamp_idle_if_unused(b);
        }
    }
    drop(g);
    drop(last_submit);
    sweep_release_owners();
}

/// Reset `list` on the title's allocator `alloc`, committing its new recording association
/// only after native Reset succeeds. No pool lock is held across the driver call.
pub fn reset_list(list: usize, alloc: usize, ty: i32, reset: impl FnOnce(usize) -> HRESULT) -> HRESULT {
    let backing = current(alloc);
    let hr = {
        let _in_reset = super::late_release::InListReset::enter();
        reset(backing)
    };
    if hr < 0 || !enabled() || alloc == 0 {
        return hr;
    }
    let mut g = STATE.lock().unwrap();
    let s = global_state(&mut g);
    if ty >= 0 {
        s.types.insert(alloc, ty);
    }
    move_list(s, list, backing);
    *s.recordings.entry(list).or_default() += 1;
    hr
}

#[cfg(test)]
pub(super) use recording_backing as recording_backing_for_test;

/// The type the pool knows of the title's allocator `alloc`.
#[cfg(test)]
pub(super) fn type_for_test(alloc: usize) -> Option<i32> {
    STATE.lock().unwrap().as_ref()?.types.get(&alloc).copied()
}

pub(super) fn recording_backing(list: usize) -> Option<usize> {
    STATE.lock().unwrap().as_ref()?.of_list.get(&list).copied()
}

/// The title's allocator `alloc` stands for the PC allocator `pc` (as after a Reset put its own
/// aside); `pc == alloc` ends that.
#[cfg(test)]
pub(super) fn stand_in_for_test(alloc: usize, pc: usize) {
    let mut g = STATE.lock().unwrap();
    global_state(&mut g).cur_insert(alloc, pc);
}

/// Take away an allocator of a test that is no COM object and that `list` still records on: left
/// here, it would be released once a list of another test at `list`'s address goes.
#[cfg(test)]
pub(super) fn remove_busy_for_test(list: usize, raw: usize) {
    let mut g = STATE.lock().unwrap();
    let s = g.as_mut().unwrap();
    assert_eq!(s.of_list.remove(&list), Some(raw));
    let gone = s.backings.remove(&raw);
    drop(g);
    assert!(gone.is_some_and(|b| b.retire_when_free), "the allocator waits for its list");
}

/// Take away what the pool keeps of a test's own allocator, before the test releases it. `forget`
/// keeps a busy one (after a failed signal: for good) and later releases a reference, but the test
/// keeps its own here: the allocator of another test at the address would meet the entry, its Reset
/// would fail and its last reference could go.
#[cfg(test)]
pub(super) fn remove_for_test(alloc: usize) {
    let gone = {
        let mut g = STATE.lock().unwrap();
        let Some(s) = g.as_mut() else { return };
        assert_eq!(namespace(s, alloc), [alloc], "nothing was put aside for it");
        s.types.remove(&alloc);
        s.of_list.retain(|_, backing| *backing != alloc);
        s.backings.remove(&alloc)
    };
    drop(gone);
    super::console_list::allocator_reset(alloc as *mut c_void);
}

/// The PC allocator the title's allocator `alloc` stands for now.
///
/// Uses an atomic swapped-allocator counter plus a 64-sharded map synchronized under `STATE`, so
/// normal unswapped calls take zero locks and swapped calls never contend on global `STATE`.
pub fn current(alloc: usize) -> usize {
    if !enabled() || SWAPPED_ALLOCS_COUNT.load(Ordering::Acquire) == 0 {
        return alloc;
    }
    SWAPPED_ALLOCS.get(alloc).unwrap_or(alloc)
}

/// `list` (of type `ty`) was made recording on the PC allocator `raw` itself
/// (CreateCommandList).
pub fn created_on(list: usize, raw: usize, ty: i32) {
    if !enabled() || raw == 0 {
        return;
    }
    let mut g = STATE.lock().unwrap();
    let s = global_state(&mut g);
    // (over what an earlier allocator at the address left: the driver took a list of this type)
    s.types.insert(raw, ty);
    move_list(s, list, raw);
    *s.recordings.entry(list).or_default() += 1;
}

unsafe fn record_resubmit_warnings(queue: *mut c_void, incomplete: &[(usize, u64, LastSubmit)]) -> usize {
    if incomplete.is_empty() {
        return 0;
    }
    let mut warnings = Vec::with_capacity(incomplete.len());
    let found = {
        let mut g = lock_for_submit();
        let Some(s) = g.as_mut() else { return 0 };
        let mut found = 0;
        for (list, lifetime, observed) in incomplete {
            if s.list_lifetimes.get(list) != Some(lifetime)
                || s.last_submit.get(list).is_none_or(|current| !same_submit(current, observed))
            {
                continue;
            }
            let same_recording = s.recordings.get(list).copied().unwrap_or(0) == observed.recording;
            let same_queue = observed.queue == queue as usize;
            found += 1;
            s.resubmits += 1;
            let n = s.resubmits;
            if n <= 8 || n.is_power_of_two() {
                warnings.push((*list, same_recording, same_queue, n));
            }
        }
        found
    };
    let show_list = super::dred::dred_ei();
    for (list, same_recording, same_queue, n) in warnings {
        let list_note = if show_list { format!(" list {list:#x}") } else { String::new() };
        crate::xlog_warn!(
            "D3D12.X: a command list{list_note} is submitted while its previous submit is still on the GPU ({}, {}; #{n} so far) – the PC does not allow it (debug layer id 553)",
            if same_recording { "the same recording" } else { "a new recording" },
            if same_queue { "the same queue" } else { "another queue" },
        );
    }
    found
}

/// Diagnostic (#1452): `lists` are about to be submitted to `queue`. A PC list whose previous
/// submit the GPU has not finished must not be submitted again on the PC (debug layer id 553,
/// "the command queue fence has not advanced past previous executions of the command list");
/// a console lets a title do it. Logged (the first 8, then at powers of two) with whether it is
/// the same recording and the same queue. Every submitted PC list is seen (`executed` marks them all).
pub unsafe fn note_resubmits(queue: *mut c_void, lists: &[*mut c_void]) -> usize {
    if !enabled() {
        return 0;
    }
    // A driver query may block or call back into UCL. Keep strong fence snapshots alive, but
    // never make GetCompletedValue while the allocator pool's global state is locked.
    let mut probes = Vec::with_capacity(lists.len());
    {
        let g = lock_for_submit();
        let Some(s) = g.as_ref() else { return 0 };
        for &list in lists {
            let list = list as usize;
            if let (Some(&lifetime), Some(last)) = (s.list_lifetimes.get(&list), s.last_submit.get(&list)) {
                probes.push((list, lifetime, last.clone()));
            }
        }
    }
    let incomplete: Vec<_> = probes
        .into_iter()
        .filter(|(_, _, last)| {
            let done = super::real::fence_completed(&last.fence);
            done != u64::MAX && done < last.value
        })
        .collect();
    record_resubmit_warnings(queue, &incomplete)
}

/// How long one bounded wait slice polls for the previous submits of resubmitted lists
/// (`UCL_RESUBMIT_WAIT_MS`, default 2 000 ms; clamped to >= 1 ms so bounded waits never skip
/// gating and dual-submit an unfinished command list).
fn resubmit_wait() -> std::time::Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_millis(
        *MS.get_or_init(|| {
            std::env::var("UCL_RESUBMIT_WAIT_MS")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(2000)
                .max(1)
        }),
    )
}

/// Cumulative counts of bounded resubmit waits vs bounded resubmit wait timeouts (kept distinct
/// so timeout logs never conflate total waits with timeouts).
static RESUBMIT_WAITS: AtomicU64 = AtomicU64::new(0);
static RESUBMIT_WAIT_TIMEOUTS: AtomicU64 = AtomicU64::new(0);

/// Record one completed or timed-out bounded resubmit wait, returning `(total_waits, timeouts)`.
fn record_resubmit_wait_counters(
    waits: &AtomicU64,
    timeouts: &AtomicU64,
    timed_out: bool,
) -> (u64, u64) {
    let total_waits = waits.fetch_add(1, Ordering::Relaxed) + 1;
    let total_timeouts = if timed_out {
        timeouts.fetch_add(1, Ordering::Relaxed) + 1
    } else {
        timeouts.load(Ordering::Relaxed)
    };
    (total_waits, total_timeouts)
}

#[cfg(test)]
fn resubmit_wait_counters_for_test() -> (u64, u64) {
    (
        RESUBMIT_WAITS.load(Ordering::Relaxed),
        RESUBMIT_WAIT_TIMEOUTS.load(Ordering::Relaxed),
    )
}

/// Poll every `(item, value)` in `pending` using `completed` until all reach `value` or
/// `deadline` expires. Returns how many entries timed out and, when `late_indices` is `Some`,
/// records their exact indices from that same observation.
fn poll_until_with<T>(
    pending: &[(T, u64)],
    deadline: std::time::Instant,
    mut completed: impl FnMut(&T) -> u64,
    mut late_indices: Option<&mut Vec<usize>>,
) -> usize {
    let mut late = 0;
    for (idx, (fence, value)) in pending.iter().enumerate() {
        let mut polls = 0u32;
        while completed(fence) < *value {
            if std::time::Instant::now() >= deadline {
                late += 1;
                if let Some(out) = late_indices.as_deref_mut() {
                    out.push(idx);
                }
                break;
            }
            if polls < 64 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            polls += 1;
        }
    }
    late
}

/// Poll every `(fence, value)` in `pending` until all complete (or device removal, where
/// `fence_completed` returns `u64::MAX`), stopping at `deadline`. Returns how many did not finish
/// before `deadline`.
pub(super) unsafe fn poll_fences_until(pending: &[(ID3D12Fence, u64)], deadline: std::time::Instant) -> usize {
    // (UCL's own fence, read without the title's hook; a removed device reads as the largest
    // value: no wait then. Such a submit is milliseconds from done: a short poll)
    poll_until_with(pending, deadline, |f| super::real::fence_completed(f), None)
}

fn format_late_lists(pending_lists: &[usize], late_indices: &[usize]) -> String {
    let late_ptrs: Vec<String> = late_indices
        .iter()
        .filter_map(|&i| pending_lists.get(i))
        .map(|l| format!("{l:#x}"))
        .collect();
    format!(" (late lists: [{}])", late_ptrs.join(", "))
}

/// Default maximum total wall-clock wait across all bounded resubmit wait slices for one chunk.
const RESUBMIT_MAX_WAIT_DEFAULT_MS: u64 = 10_000;

/// Maximum total wall-clock duration a chunk may wait across bounded resubmit slices before
/// aborting cleanly with `ResubmitWaitOutcome::Removed` (`UCL_RESUBMIT_MAX_WAIT_MS`, default
/// 10 000 ms; clamped to >= 1 ms).
pub(super) fn resubmit_max_wait() -> std::time::Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_millis(
        *MS.get_or_init(|| {
            std::env::var("UCL_RESUBMIT_MAX_WAIT_MS")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(RESUBMIT_MAX_WAIT_DEFAULT_MS)
                .max(1)
        }),
    )
}

#[derive(Clone)]
struct ResubmitProbe {
    list: usize,
    lifetime: Option<u64>,
    recording: u64,
    last: Option<LastSubmit>,
    /// True if `s.submit_pins[(list, lifetime)] > self_pins` at snapshot time (another concurrent
    /// submission holds an armed or reserved pin for this list).
    other_submit_pins: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResubmitPollResult {
    Completed,
    TimedOut(usize),
    Removed,
}

fn list_has_other_submit_pins(s: &State, list: usize, lifetime: Option<u64>, self_pins: usize) -> bool {
    let Some(lt) = lifetime else { return false };
    s.submit_pins.get(&(list, lt)).copied().unwrap_or(0) > self_pins
}

fn pin_session_identities(session: &mut Option<&mut ResubmitSession>, probes: &[ResubmitProbe]) {
    if let Some(sess) = session.as_deref_mut() {
        if sess.identities.is_none() && !probes.is_empty() {
            sess.identities = Some(
                probes
                    .iter()
                    .map(|p| ListIdentity { list: p.list, lifetime: p.lifetime, recording: p.recording })
                    .collect(),
            );
        }
    }
}

/// Snapshot `(list, lifetime, recording, last_submit, other_submit_pins)` under `STATE` without
/// ever querying `fence_completed` or dropping any COM fence while `STATE` is held. Validates
/// every list identity against `expected` BEFORE cloning any `ID3D12Fence`.
fn snapshot_resubmit_probes_in(
    s: &State,
    lists: &[*mut c_void],
    expected: Option<&[ListIdentity]>,
    self_pins: usize,
) -> Result<Vec<ResubmitProbe>, ()> {
    if let Some(expected_ids) = expected {
        for id in expected_ids {
            if s.list_lifetimes.get(&id.list).copied() != id.lifetime
                || s.recordings.get(&id.list).copied().unwrap_or(0) != id.recording
            {
                return Err(());
            }
        }
        let mut probes = Vec::with_capacity(expected_ids.len());
        for id in expected_ids {
            probes.push(ResubmitProbe {
                list: id.list,
                lifetime: id.lifetime,
                recording: id.recording,
                last: s.last_submit.get(&id.list).cloned(),
                other_submit_pins: list_has_other_submit_pins(s, id.list, id.lifetime, self_pins),
            });
        }
        return Ok(probes);
    }
    let mut unique: Vec<usize> = Vec::with_capacity(lists.len());
    for &l in lists {
        let key = l as usize;
        if !unique.contains(&key) {
            unique.push(key);
        }
    }
    let mut probes = Vec::with_capacity(unique.len());
    for list in unique {
        let lifetime = s.list_lifetimes.get(&list).copied();
        probes.push(ResubmitProbe {
            list,
            lifetime,
            recording: s.recordings.get(&list).copied().unwrap_or(0),
            last: s.last_submit.get(&list).cloned(),
            other_submit_pins: list_has_other_submit_pins(s, list, lifetime, self_pins),
        });
    }
    Ok(probes)
}

fn revalidate_probes_in(
    s: &State,
    probes: &[ResubmitProbe],
    check_last_submit: bool,
    self_pins: usize,
) -> ResubmitWaitOutcome {
    for probe in probes {
        if s.list_lifetimes.get(&probe.list).copied() != probe.lifetime
            || s.recordings.get(&probe.list).copied().unwrap_or(0) != probe.recording
        {
            return ResubmitWaitOutcome::Removed;
        }
        if check_last_submit {
            if list_has_other_submit_pins(s, probe.list, probe.lifetime, self_pins) {
                return ResubmitWaitOutcome::Pending;
            }
            match (&probe.last, s.last_submit.get(&probe.list)) {
                (None, None) => {}
                (Some(observed), Some(current)) if same_submit(current, observed) => {}
                (Some(_), None) => {
                    // Prior retired queue was forgotten after its retirement fence completed while
                    // this list's `(lifetime, recording)` stayed intact.
                }
                (_, Some(_)) => {
                    // Another concurrent submission published a newer `LastSubmit` while unlocked;
                    // do not declare Ready until that submission is checked/waited on as well.
                    return ResubmitWaitOutcome::Pending;
                }
            }
        }
    }
    ResubmitWaitOutcome::Ready
}

fn check_identities_valid(probes: &[ResubmitProbe]) -> bool {
    let g = lock_for_submit();
    match g.as_ref() {
        Some(s) => revalidate_probes_in(s, probes, false, 0) == ResubmitWaitOutcome::Ready,
        None => probes.iter().all(|p| p.lifetime.is_none() && p.recording == 0),
    }
}

/// Poll until no probe has `submit_pins > self_pins` or `deadline` expires, aborting immediately
/// on lifetime/recording invalidation or device removal. Never calls `fence_completed` under `STATE`.
fn poll_submit_pins_until_with(
    probes: &[ResubmitProbe],
    self_pins: usize,
    deadline: std::time::Instant,
    mut device_removed: impl FnMut() -> bool,
) -> ResubmitPollResult {
    let mut polls = 0u32;
    loop {
        let (invalid, pinned_count) = {
            let g = lock_for_submit();
            match g.as_ref() {
                Some(s) => {
                    if revalidate_probes_in(s, probes, false, self_pins) == ResubmitWaitOutcome::Removed {
                        (true, 0)
                    } else {
                        let count = probes
                            .iter()
                            .filter(|p| list_has_other_submit_pins(s, p.list, p.lifetime, self_pins))
                            .count();
                        (false, count)
                    }
                }
                None => (probes.iter().any(|p| p.lifetime.is_some() || p.recording != 0), 0),
            }
        };
        if invalid {
            return ResubmitPollResult::Removed;
        }
        if pinned_count == 0 {
            return ResubmitPollResult::Completed;
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            if device_removed() {
                return ResubmitPollResult::Removed;
            }
            return ResubmitPollResult::TimedOut(pinned_count);
        }
        if (polls == 0 || polls % 64 == 0) && device_removed() {
            return ResubmitPollResult::Removed;
        }
        if polls < 64 {
            std::thread::yield_now();
        } else {
            let rem = deadline.saturating_duration_since(now);
            std::thread::sleep(std::time::Duration::from_micros(200).min(rem));
        }
        polls += 1;
    }
}

/// Query the process's D3D12 device removal status strictly outside `STATE`.
unsafe fn device_is_removed() -> bool {
    let raw = super::real::device_raw();
    ID3D12Device::from_raw_borrowed(&raw).is_some_and(|dev| dev.GetDeviceRemovedReason().is_err())
}

/// Poll every `(item, value)` in `pending` strictly outside `STATE` until all complete,
/// `deadline` expires, a fence returns `u64::MAX`, `device_removed` becomes true, or
/// `still_valid` becomes false.
fn poll_resubmits_until_with<T>(
    pending: &[(T, u64)],
    deadline: std::time::Instant,
    mut completed: impl FnMut(&T) -> u64,
    mut device_removed: impl FnMut() -> bool,
    mut still_valid: impl FnMut() -> bool,
    mut late_indices: Option<&mut Vec<usize>>,
) -> ResubmitPollResult {
    let mut late = 0usize;
    for (idx, (fence, value)) in pending.iter().enumerate() {
        let mut polls = 0u32;
        loop {
            let done = completed(fence);
            if done == u64::MAX {
                return ResubmitPollResult::Removed;
            }
            if done >= *value {
                break;
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                if device_removed() {
                    return ResubmitPollResult::Removed;
                }
                late += 1;
                if let Some(out) = late_indices.as_deref_mut() {
                    out.push(idx);
                }
                break;
            }
            if polls == 0 || polls % 64 == 0 {
                if device_removed() || !still_valid() {
                    return ResubmitPollResult::Removed;
                }
            }
            if polls < 64 {
                std::thread::yield_now();
            } else {
                let rem = deadline.saturating_duration_since(now);
                std::thread::sleep(std::time::Duration::from_micros(200).min(rem));
            }
            polls += 1;
        }
    }
    if late > 0 {
        ResubmitPollResult::TimedOut(late)
    } else {
        ResubmitPollResult::Completed
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn wait_for_previous_submits_with(
    queue_for_note: Option<*mut c_void>,
    lists: &[*mut c_void],
    mut session: Option<&mut ResubmitSession>,
    self_pins: usize,
    limit: std::time::Duration,
    mut fence_done: impl FnMut(&ID3D12Fence) -> u64,
    mut is_device_removed: impl FnMut() -> bool,
) -> ResubmitWaitReport {
    if !enabled() {
        return ResubmitWaitReport { outcome: ResubmitWaitOutcome::Ready, waited: 0, late: 0 };
    }
    if lists.is_empty() {
        let outcome = if is_device_removed() {
            ResubmitWaitOutcome::Removed
        } else {
            ResubmitWaitOutcome::Ready
        };
        return ResubmitWaitReport { outcome, waited: 0, late: 0 };
    }
    let had_prior_session = session.as_deref().is_some_and(|sess| sess.identities.is_some());
    // Step 1: Snapshot `(list, lifetime, recording, last_submit, other_submit_pins)` under `STATE`
    // (never calling `fence_completed` or COM waits while `STATE` is held).
    let probes = {
        let expected = session.as_deref().and_then(|sess| sess.identities.as_deref());
        let g = lock_for_submit();
        match g.as_ref() {
            None => {
                if expected.is_some_and(|ids| ids.iter().any(|id| id.lifetime.is_some() || id.recording != 0)) {
                    return ResubmitWaitReport { outcome: ResubmitWaitOutcome::Removed, waited: 0, late: 0 };
                }
                Vec::new()
            }
            Some(s) => match snapshot_resubmit_probes_in(s, lists, expected, self_pins) {
                Ok(probes) => probes,
                Err(()) => {
                    return ResubmitWaitReport { outcome: ResubmitWaitOutcome::Removed, waited: 0, late: 0 };
                }
            },
        }
    };

    // Step 2: Unlocked initial completion check strictly outside `STATE`.
    let mut pending: Vec<(ID3D12Fence, u64)> = Vec::new();
    let mut pending_slots: Vec<usize> = Vec::new();
    let mut queried_any_fence = false;
    let mut any_other_pins = false;
    for (idx, probe) in probes.iter().enumerate() {
        any_other_pins |= probe.other_submit_pins;
        let Some(last) = probe.last.as_ref() else { continue };
        queried_any_fence = true;
        let done = fence_done(&last.fence);
        if done == u64::MAX {
            return ResubmitWaitReport { outcome: ResubmitWaitOutcome::Removed, waited: 0, late: 0 };
        }
        if done < last.value {
            pending.push((last.fence.clone(), last.value));
            pending_slots.push(idx);
        }
    }

    if is_device_removed() {
        return ResubmitWaitReport { outcome: ResubmitWaitOutcome::Removed, waited: 0, late: 0 };
    }

    if pending.is_empty() && !any_other_pins {
        if !queried_any_fence && !had_prior_session {
            return ResubmitWaitReport { outcome: ResubmitWaitOutcome::Ready, waited: 0, late: 0 };
        }
        let outcome = {
            let g = lock_for_submit();
            match g.as_ref() {
                Some(s) => revalidate_probes_in(s, &probes, true, self_pins),
                None => {
                    if probes.iter().any(|p| p.lifetime.is_some() || p.recording != 0) {
                        ResubmitWaitOutcome::Removed
                    } else {
                        ResubmitWaitOutcome::Ready
                    }
                }
            }
        };
        if outcome == ResubmitWaitOutcome::Pending {
            pin_session_identities(&mut session, &probes);
        }
        return ResubmitWaitReport { outcome, waited: 0, late: 0 };
    }

    // At least one list still has an in-flight previous submission or concurrent armed submit pin:
    // record the chunk's initial `(lifetime, recording)` identities on the session (if not yet
    // captured) and emit the diagnostic resubmit warning at most once per chunk attempt.
    pin_session_identities(&mut session, &probes);
    if let Some(queue) = queue_for_note {
        let should_note = session.as_deref().is_none_or(|sess| !sess.resubmit_noted);
        if should_note {
            let incomplete: Vec<(usize, u64, LastSubmit)> = pending_slots
                .iter()
                .filter_map(|&idx| {
                    let p = &probes[idx];
                    Some((p.list, p.lifetime?, p.last.clone()?))
                })
                .collect();
            if !incomplete.is_empty() {
                record_resubmit_warnings(queue, &incomplete);
            }
            if let Some(sess) = session.as_deref_mut() {
                sess.resubmit_noted = true;
            }
        }
    }

    let in_flight_count = probes
        .iter()
        .enumerate()
        .filter(|(idx, p)| p.other_submit_pins || pending_slots.contains(idx))
        .count();

    // Non-blocking check (`limit == 0`): revalidate `(lifetime, recording)` and return `Pending`
    // immediately so the caller releases queue locks before waiting. Never log a timeout here.
    if limit.is_zero() {
        let outcome = if check_identities_valid(&probes) {
            ResubmitWaitOutcome::Pending
        } else {
            ResubmitWaitOutcome::Removed
        };
        return ResubmitWaitReport { outcome, waited: in_flight_count, late: in_flight_count };
    }

    // Step 3: Bounded wait slice strictly outside `STATE` (fences first, then any concurrent pins).
    let track_lists = super::dred::dred_ei();
    let start = std::time::Instant::now();
    let deadline = start + limit;
    let mut late_indices: Vec<usize> = Vec::new();
    let poll_result = if !pending.is_empty() {
        poll_resubmits_until_with(
            &pending,
            deadline,
            &mut fence_done,
            &mut is_device_removed,
            || check_identities_valid(&probes),
            track_lists.then_some(&mut late_indices),
        )
    } else {
        ResubmitPollResult::Completed
    };
    let poll_result = match poll_result {
        ResubmitPollResult::Completed if any_other_pins => {
            poll_submit_pins_until_with(&probes, self_pins, deadline, &mut is_device_removed)
        }
        other => other,
    };
    super::gpu_watchdog::own_wait(start.elapsed());

    match poll_result {
        ResubmitPollResult::Removed => {
            ResubmitWaitReport { outcome: ResubmitWaitOutcome::Removed, waited: in_flight_count, late: 0 }
        }
        ResubmitPollResult::TimedOut(late) => {
            if is_device_removed() || !check_identities_valid(&probes) {
                return ResubmitWaitReport { outcome: ResubmitWaitOutcome::Removed, waited: in_flight_count, late: 0 };
            }
            let (total_waits, timeouts) =
                record_resubmit_wait_counters(&RESUBMIT_WAITS, &RESUBMIT_WAIT_TIMEOUTS, true);
            if timeouts <= 16 || timeouts.is_power_of_two() || limit >= std::time::Duration::from_secs(1) {
                let late_lists = if track_lists && !late_indices.is_empty() {
                    let pending_lists: Vec<usize> = pending_slots.iter().map(|&idx| probes[idx].list).collect();
                    format_late_lists(&pending_lists, &late_indices)
                } else {
                    String::new()
                };
                crate::xlog_warn!(
                    "D3D12.X: {late} of {in_flight_count} previous submits of lists submitted again were not done after {} ms – deferring execution until done{late_lists} (timeout #{timeouts}, wait #{total_waits})",
                    limit.as_millis(),
                );
            }
            ResubmitWaitReport { outcome: ResubmitWaitOutcome::Pending, waited: in_flight_count, late }
        }
        ResubmitPollResult::Completed => {
            if is_device_removed() {
                return ResubmitWaitReport { outcome: ResubmitWaitOutcome::Removed, waited: in_flight_count, late: 0 };
            }
            let outcome = {
                let g = lock_for_submit();
                match g.as_ref() {
                    Some(s) => revalidate_probes_in(s, &probes, true, self_pins),
                    None => ResubmitWaitOutcome::Removed,
                }
            };
            if outcome == ResubmitWaitOutcome::Ready {
                let (total_waits, _) =
                    record_resubmit_wait_counters(&RESUBMIT_WAITS, &RESUBMIT_WAIT_TIMEOUTS, false);
                if total_waits <= 8 || total_waits.is_power_of_two() {
                    crate::xlog_info!(
                        "D3D12.X: a submit waited {:.1} ms for the previous submits of {in_flight_count} of its lists (wait #{total_waits})",
                        start.elapsed().as_secs_f64() * 1e3,
                    );
                }
            }
            ResubmitWaitReport { outcome, waited: in_flight_count, late: 0 }
        }
    }
}

/// Non-blocking resubmit readiness check run inside `queue_submit::with` and `SubmissionGate`'s
/// `prepare` hook (where `BeginSubmit` holds `self_pins = 1` per unique list). Never sleeps or
/// holds `STATE` across `fence_completed`.
pub(super) unsafe fn check_resubmit_ready(
    queue: *mut c_void,
    lists: &[*mut c_void],
    session: &mut ResubmitSession,
) -> ResubmitWaitOutcome {
    wait_for_previous_submits_with(
        Some(queue),
        lists,
        Some(session),
        1,
        std::time::Duration::ZERO,
        |f| super::real::fence_completed(f),
        || device_is_removed(),
    )
    .outcome
}

/// Wait one bounded slice (`min(UCL_RESUBMIT_WAIT_MS, max_slice)`) strictly outside `STATE` and
/// outside `BeginSubmit` (`self_pins = 0`) and outside any `queue_submit` lease until all prior
/// submits and concurrent armed pins for `lists` finish, or return `Pending` / `Removed`.
pub(super) unsafe fn wait_for_previous_submits_capped(
    lists: &[*mut c_void],
    session: &mut ResubmitSession,
    max_slice: std::time::Duration,
) -> ResubmitWaitOutcome {
    let slice = resubmit_wait().min(max_slice);
    wait_for_previous_submits_with(
        None,
        lists,
        Some(session),
        0,
        slice,
        |f| super::real::fence_completed(f),
        || device_is_removed(),
    )
    .outcome
}

/// Snapshot and log diagnostic details (queue, list, previous queue, fence pointer, completed /
/// target value, and active submit pins) strictly outside `STATE` when a chunk exhausts
/// `UCL_RESUBMIT_MAX_WAIT_MS`.
pub(super) unsafe fn log_resubmit_max_wait_abort(
    queue: *mut c_void,
    lists: &[*mut c_void],
    waited: std::time::Duration,
    max_wait: std::time::Duration,
) {
    let snaps: Vec<(usize, Option<LastSubmit>, usize)> = {
        let g = lock_for_submit();
        match g.as_ref() {
            Some(s) => {
                let mut unique = Vec::with_capacity(lists.len());
                for &l in lists {
                    let key = l as usize;
                    if !unique.contains(&key) {
                        unique.push(key);
                    }
                }
                unique
                    .into_iter()
                    .map(|list| {
                        let lt = s.list_lifetimes.get(&list).copied();
                        let pins = lt.map_or(0, |lt| s.submit_pins.get(&(list, lt)).copied().unwrap_or(0));
                        let last = s.last_submit.get(&list).cloned();
                        (list, last, pins)
                    })
                    .collect()
            }
            None => Vec::new(),
        }
    };
    let mut details = Vec::new();
    for (list, last, pins) in &snaps {
        if let Some(sub) = last {
            let done = super::real::fence_completed(&sub.fence);
            if done == u64::MAX || done < sub.value || *pins > 0 {
                details.push(format!(
                    "list={list:#x} prev_q={:#x} fence={:#x} done={done:#x}/target={:#x} pins={pins}",
                    sub.queue,
                    sub.fence.as_raw() as usize,
                    sub.value,
                ));
            }
        } else if *pins > 0 {
            details.push(format!("list={list:#x} no_last_submit pins={pins}"));
        }
    }
    drop(snaps);
    crate::xlog_warn!(
        "D3D12.X: resubmit wait on queue {:#x} exceeded max ceiling ({} ms, waited {:.1} ms) – aborting chunk without dual-submitting [{}]",
        queue as usize,
        max_wait.as_millis(),
        waited.as_secs_f64() * 1e3,
        details.join("; "),
    );
}

/// Ensure every list in `lists` has a concrete `list_lifetimes` entry so an early pre-wait
/// session captured before `begin_submit` matches the exact lifetime `begin_submit` will observe.
fn ensure_list_lifetimes(lists: &[*mut c_void]) {
    if !enabled() || lists.is_empty() {
        return;
    }
    let mut g = lock_for_submit();
    let s = global_state(&mut g);
    for &l in lists {
        let list = l as usize;
        s.list_lifetimes.entry(list).or_insert_with(|| {
            s.next_list_lifetime = s.next_list_lifetime.wrapping_add(1).max(1);
            s.next_list_lifetime
        });
    }
}

/// Drain any in-flight prior submission of `lists` strictly outside `queue_submit`, `STATE`, and
/// `TrackedWriteGuard` before `prepare_title_submission_with_writes` runs. Returns
/// `(outcome, remaining_max_wait)` and accumulates wait time into `prev_wait`.
pub(super) unsafe fn prewait_resubmit_unlocked(
    queue: *mut c_void,
    lists: &[*mut c_void],
    session: &mut ResubmitSession,
    max_wait: std::time::Duration,
    prev_wait: &std::cell::Cell<std::time::Duration>,
) -> (ResubmitWaitOutcome, std::time::Duration) {
    if !enabled() || lists.is_empty() {
        return (ResubmitWaitOutcome::Ready, max_wait);
    }
    ensure_list_lifetimes(lists);
    let t0 = std::time::Instant::now();
    let initial = wait_for_previous_submits_with(
        Some(queue),
        lists,
        Some(session),
        0,
        std::time::Duration::ZERO,
        |f| super::real::fence_completed(f),
        || device_is_removed(),
    )
    .outcome;
    prev_wait.set(prev_wait.get() + t0.elapsed());
    match initial {
        ResubmitWaitOutcome::Ready => return (ResubmitWaitOutcome::Ready, max_wait),
        ResubmitWaitOutcome::Removed => return (ResubmitWaitOutcome::Removed, std::time::Duration::ZERO),
        ResubmitWaitOutcome::Pending => {}
    }
    let started = std::time::Instant::now();
    loop {
        let elapsed = started.elapsed();
        let Some(remaining) = max_wait.checked_sub(elapsed).filter(|r| !r.is_zero()) else {
            log_resubmit_max_wait_abort(queue, lists, elapsed, max_wait);
            return (ResubmitWaitOutcome::Removed, std::time::Duration::ZERO);
        };
        let ts = std::time::Instant::now();
        let outcome = wait_for_previous_submits_capped(lists, session, remaining);
        prev_wait.set(prev_wait.get() + ts.elapsed());
        match outcome {
            ResubmitWaitOutcome::Ready => {
                let rem = max_wait.saturating_sub(started.elapsed());
                return (ResubmitWaitOutcome::Ready, rem);
            }
            ResubmitWaitOutcome::Removed => {
                return (ResubmitWaitOutcome::Removed, std::time::Duration::ZERO);
            }
            ResubmitWaitOutcome::Pending => {
                let elapsed = started.elapsed();
                if elapsed >= max_wait {
                    log_resubmit_max_wait_abort(queue, lists, elapsed, max_wait);
                    return (ResubmitWaitOutcome::Removed, std::time::Duration::ZERO);
                }
                std::thread::yield_now();
            }
        }
    }
}

#[cfg(test)]
unsafe fn wait_for_previous_submits_within(lists: &[*mut c_void], limit: std::time::Duration) -> ResubmitWaitReport {
    wait_for_previous_submits_with(
        None,
        lists,
        None,
        0,
        limit,
        |f| super::real::fence_completed(f),
        || device_is_removed(),
    )
}

/// Whether the GPU has not finished the last submit of the PC list `list` (#1452: it must not be
/// submitted again before that; `title_list` records the title's next recording elsewhere).
/// (`fence_completed`: UCL's own fence, without the title's hook, STATE unlocked)
pub fn in_flight(list: usize) -> bool {
    let (lifetime, last) = {
        let g = STATE.lock().unwrap();
        let Some(s) = g.as_ref() else { return false };
        let Some(&lifetime) = s.list_lifetimes.get(&list) else { return false };
        if s.submit_pins.get(&(list, lifetime)).copied().unwrap_or(0) != 0 {
            return true;
        }
        let Some(last) = s.last_submit.get(&list).cloned() else { return false };
        (lifetime, last)
    };
    if fence_is_in_flight(unsafe { super::real::fence_completed(&last.fence) }, last.value) {
        return true;
    }
    // If the address changed generation, or another submit was reserved/published while the
    // driver call ran, fail closed. The caller may spend another list/allocator but cannot reset
    // storage that newly became busy.
    let g = STATE.lock().unwrap();
    let Some(s) = g.as_ref() else { return false };
    s.list_lifetimes.get(&list) != Some(&lifetime)
        || s.submit_pins.get(&(list, lifetime)).copied().unwrap_or(0) != 0
        || s.last_submit.get(&list).is_none_or(|current| !same_submit(current, &last))
}

/// Compatibility helper for tests that submit directly instead of using `SubmissionGate`.
#[cfg(test)]
pub unsafe fn executed(queue: *mut c_void, lists: &[*mut c_void]) {
    let Some(begin) = begin_submit(lists) else { return };
    let _ = begin.execution_possible().finish(queue);
}

// Only a hint for hot submit paths. All changes to the queue and flag happen together under STATE.
static OWN_WAITING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The list's segments are going away. Unpin recordings, leaving submit reservations and marks
/// intact. Keep the actual owner until all its backings are idle: its hooked final Release also
/// drains the split-dispatch scratch parked on the allocator.
pub(super) fn retire_own_allocator(owner: ID3D12CommandAllocator) {
    let key = owner.as_raw() as usize;
    {
        let mut g = STATE.lock().unwrap();
        let Some(s) = g.as_mut() else { return };
        unpin_users_in(s, key);
    }
    if !own_is_idle(key) {
        let mut g = STATE.lock().unwrap();
        global_state(&mut g).retiring_own.push(owner);
        OWN_WAITING.store(true, Ordering::Release);
    }
}

fn own_is_idle(key: usize) -> bool {
    let (mine, probes) = {
        let g = STATE.lock().unwrap();
        let Some(s) = g.as_ref() else { return false };
        if s.resetting.contains_key(&key) { return false }
        namespace_probes(s, key)
    };
    if !probes.iter().all(|probe| unsafe { probe.free() }) {
        return false;
    }
    let g = STATE.lock().unwrap();
    let Some(s) = g.as_ref() else { return false };
    !s.resetting.contains_key(&key) && namespace_matches(s, key, &mine, &probes)
}

/// Detach the batch before polling fences or dropping COM objects. Both can call back into
/// this pool. A changed namespace, a reset or an unresolved mark waits for a later sweep.
pub(super) fn sweep_own_allocators() {
    if !OWN_WAITING.load(Ordering::Acquire) {
        return;
    }
    let mut pending = {
        let mut g = STATE.lock().unwrap();
        let Some(s) = g.as_mut() else { return };
        OWN_WAITING.store(false, Ordering::Release);
        std::mem::take(&mut s.retiring_own)
    };
    pending.retain(|owner| !own_is_idle(owner.as_raw() as usize));
    if !pending.is_empty() {
        let mut g = STATE.lock().unwrap();
        let s = global_state(&mut g);
        if s.retiring_own.is_empty() {
            s.retiring_own = pending;
        } else {
            s.retiring_own.append(&mut pending);
        }
        OWN_WAITING.store(true, Ordering::Release);
    }
}

fn unpin_users_in(s: &mut State, alloc: usize) {
    let mine: Vec<usize> = s.cur.get(&alloc).copied().into_iter().chain(s.aside.get(&alloc).into_iter().flatten().copied()).chain([alloc]).collect();
    for b in mine {
        if let Some(b) = s.backings.get_mut(&b) {
            for l in std::mem::take(&mut b.users) {
                s.of_list.remove(&l);
            }
            stamp_idle_if_unused(b);
        }
    }
}

/// Whether the GPU may still run a recording made on the title's allocator `alloc`.
pub(super) unsafe fn allocator_in_flight(alloc: usize) -> bool {
    let (mine, probes) = {
        let g = STATE.lock().unwrap();
        let Some(s) = g.as_ref() else { return false };
        namespace_probes(s, alloc)
    };
    let busy = probes.iter().any(|probe| probe.in_flight());
    let stable = {
        let g = STATE.lock().unwrap();
        let Some(s) = g.as_ref() else { return false };
        namespace_matches(s, alloc, &mine, &probes)
    };
    sweep_release_owners();
    busy || !stable
}

/// The title's allocator `alloc` reached its logical final Release. Detach its namespace now;
/// backings still used by recordings/submits retain their native owner until a later sweep.
unsafe fn forget_in(s: &mut State, alloc: usize, free: &HashSet<usize>) -> (Vec<usize>, Vec<Backing>) {
    s.types.remove(&alloc);
    s.resetting.remove(&alloc);
    let mut mine: Vec<usize> = s.aside.remove(&alloc).unwrap_or_default();
    mine.extend(s.cur_remove(alloc));
    mine.push(alloc);
    mine.sort_unstable();
    mine.dedup();
    let mut made = Vec::new();
    let mut removed = Vec::new();
    for b in mine {
        if s.backings.contains_key(&b) && !free.contains(&b) {
            if let Some(backing) = s.backings.get_mut(&b) {
                backing.retire_when_free = true;
            }
            continue;
        }
        if let Some(mut gone) = s.backings.remove(&b) {
            for l in gone.users.drain() {
                s.of_list.remove(&l);
            }
            if gone.release_owner.is_none() && b != alloc {
                made.push(b);
            }
            removed.push(gone);
        } else if b != alloc {
            made.push(b);
        }
    }
    (made, removed)
}

pub unsafe fn forget(alloc: usize) {
    let (made, removed, free) = loop {
        let (mine, probes) = {
            let g = STATE.lock().unwrap();
            let Some(s) = g.as_ref() else {
                drop(g);
                super::console_list::allocator_reset(alloc as *mut c_void);
                return;
            };
            namespace_probes(s, alloc)
        };
        let free: HashSet<_> = probes.iter().filter(|probe| unsafe { probe.free() }).map(|probe| probe.raw).collect();
        let mut g = STATE.lock().unwrap();
        let Some(s) = g.as_mut() else { return };
        if namespace_matches(s, alloc, &mine, &probes) {
            let (made, removed) = forget_in(s, alloc, &free);
            break (made, removed, free);
        }
    };
    // Native backing ownership also keys console UMA allocations. Free only backings whose
    // exact generation was proved idle, and do it outside STATE because freeing can re-enter.
    for raw in free {
        super::real::dispatch_chain::allocator_reset(raw);
        super::console_list::allocator_reset(raw as *mut c_void);
    }
    for mut backing in removed {
        let owner = backing.release_owner.take();
        drop(backing);
        if let Some(owner) = owner {
            super::real::release_retained_allocator(owner);
        }
    }
    // (outside the lock: their Release comes back here)
    for b in made {
        drop(ID3D12CommandAllocator::from_raw(b as *mut c_void));
    }
}

/// Reset every idle aside backing of `a` once. The namespace token and backing probes make a driver
/// callback, final Release, or newly recorded list invalidate the whole unlocked batch.
unsafe fn reset_idle_aside_for(a: usize) {
    let claim = loop {
        let (mine, probes) = {
            let g = STATE.lock().unwrap();
            let Some(s) = g.as_ref() else { return };
            if s.resetting.contains_key(&a) || s.aside.get(&a).is_none_or(Vec::is_empty) {
                return;
            }
            namespace_probes(s, a)
        };
        let free = probes.iter().filter(|probe| probe.free()).map(|probe| probe.raw).collect::<HashSet<_>>();
        let mut g = STATE.lock().unwrap();
        let Some(s) = g.as_mut() else { return };
        if !namespace_matches(s, a, &mine, &probes) { continue }
        if s.resetting.contains_key(&a) { return }
        let mut work = Vec::new();
        for raw in s.aside.get(&a).into_iter().flatten().copied() {
            let Some(probe) = probes.iter().find(|probe| probe.raw == raw && free.contains(&raw) && !probe.already_reset) else { continue };
            let raw_ptr = raw as *mut c_void;
            if let Some(owner) = ID3D12CommandAllocator::from_raw_borrowed(&raw_ptr).cloned() {
                work.push((probe.clone(), owner));
            }
        }
        if work.is_empty() { return }
        let token = reserve_reset(s, a).unwrap();
        break IdleResetClaim { alloc: a, token, mine, probes, work };
    };

    let IdleResetClaim { alloc, token, mine, probes, work } = claim;
    let results = work.into_iter().map(|(probe, owner)| {
        let ok = run_reset(owner.as_raw(), |raw| super::real::reset_pc_allocator(raw)) >= 0;
        (probe, owner, ok)
    }).collect::<Vec<_>>();
    let successful = results.iter().filter(|(_, _, ok)| *ok).map(|(probe, _, _)| probe.clone()).collect::<Vec<_>>();
    let mut retired = Vec::new();
    {
        let mut g = STATE.lock().unwrap();
        if let Some(s) = g.as_mut() {
            commit_idle_resets(s, alloc, token, &mine, &probes, &successful, &mut retired);
        }
    }
    drop(retired);
    drop(results);
}

/// Reset idle aside backings for `a`, then unconditionally invoke `trim` so already-reset spares
/// aged past `UCL_ALLOC_POOL_IDLE_SECS` are still trimmed even when `reset_idle_aside_for` found
/// no un-reset work (`work.is_empty()`).
unsafe fn reclaim_idle_aside_with(a: usize, trim: impl FnOnce()) {
    reset_idle_aside_for(a);
    trim();
}

/// Reset every idle aside backing once, then run the throttled global idle-aside trim pass.
unsafe fn reclaim_idle_aside(alloc: *mut c_void) {
    reclaim_idle_aside_with(alloc as usize, || {
        trim_idle_aside(false);
    });
}

fn commit_idle_resets(
    s: &mut State,
    alloc: usize,
    token: u64,
    mine: &[usize],
    probes: &[BackingProbe],
    successful: &[BackingProbe],
    retired: &mut Vec<ID3D12Fence>,
) -> bool {
    let valid = s.resetting.get(&alloc) == Some(&token) && namespace_matches(s, alloc, mine, probes);
    if valid {
        let now = std::time::Instant::now();
        for probe in successful {
            if s.aside.get(&alloc).is_some_and(|aside| aside.contains(&probe.raw)) {
                if let Some(backing) = s.backings.get_mut(&probe.raw) {
                    retired.extend(backing.marks.drain().map(|(_, (fence, _))| fence));
                    backing.already_reset = true;
                    backing.idle_since.get_or_insert(now);
                }
            }
        }
    }
    cancel_reset(s, alloc, token);
    valid
}

/// Free spares owned by another title allocator of the same type, ordered most-recently-idle first
/// so borrowing reuses the warmest working set and lets older excess spares age out for trim.
/// The backing snapshot lets the caller ask the driver fences outside STATE, then reject a
/// candidate whose use changed meanwhile.
fn shared_aside_probes(s: &State, alloc: usize, ty: i32) -> Vec<(usize, usize, Option<BackingProbe>)> {
    let mut entries: Vec<(Option<std::time::Instant>, usize, usize, Option<BackingProbe>)> = s
        .aside
        .iter()
        .filter(|(owner, _)| {
            **owner != alloc && s.types.get(owner) == Some(&ty) && !s.resetting.contains_key(owner)
        })
        .flat_map(|(&owner, aside)| {
            aside.iter().rev().copied().filter(move |&raw| raw != owner).map(move |raw| {
                let backing = s.backings.get(&raw);
                let idle_since = backing.and_then(|b| b.idle_since);
                (idle_since, owner, raw, backing.map(|b| BackingProbe::new(raw, b)))
            })
        })
        .collect();
    entries.sort_by(|a, b| match (a.0, b.0) {
        (None, Some(_)) => std::cmp::Ordering::Less,
        (Some(_), None) => std::cmp::Ordering::Greater,
        (Some(ta), Some(tb)) => tb.cmp(&ta),
        (None, None) => std::cmp::Ordering::Equal,
    });
    entries.into_iter().map(|(_, owner, raw, probe)| (owner, raw, probe)).collect()
}

/// Pick a free aside candidate for title allocator `alloc` without FIFO-carousel starvation:
/// 1. Prefer the title's own allocator (`raw == alloc`) when free so pool-created spares move
///    into `aside` (where they can be trimmed) and future resets hit the `current == alloc` fast
///    path.
/// 2. Otherwise pick LIFO / MRU from the back of `aside` (where `commit_reset` pushes displaced
///    backings) so the active working set stays small while older excess spares age out untouched.
fn pick_aside_candidate(s: &State, alloc: usize, free: &HashSet<usize>) -> Option<usize> {
    let values = s.aside.get(&alloc)?;
    let is_free = |raw: &usize| !s.backings.contains_key(raw) || free.contains(raw);
    if values.iter().any(|raw| *raw == alloc && is_free(raw)) {
        return Some(alloc);
    }
    values.iter().rev().copied().find(|raw| is_free(raw))
}

/// Transfer one still-free shared spare into `alloc`'s namespace. A donor with a reset in progress
/// is skipped: its unlocked driver call may already target the candidate.
fn take_shared_aside(
    s: &mut State,
    alloc: usize,
    ty: i32,
    candidates: &[(usize, usize, Option<BackingProbe>)],
    free: &HashSet<usize>,
) -> bool {
    for (owner, raw, observed) in candidates {
        if !free.contains(raw)
            || s.types.get(owner) != Some(&ty)
            || s.resetting.contains_key(owner)
            || s.aside.get(owner).is_none_or(|aside| !aside.contains(raw))
        {
            continue;
        }
        let stable = match (observed, s.backings.get(raw)) {
            (Some(probe), Some(backing)) => probe.matches(backing),
            (None, None) => true,
            _ => false,
        };
        if !stable {
            continue;
        }
        let aside = s.aside.get_mut(owner).unwrap();
        aside.remove(aside.iter().position(|candidate| candidate == raw).unwrap());
        s.aside.entry(alloc).or_default().push(*raw);
        return true;
    }
    false
}

/// Whether a free reset on a swapped stand-in (`current != alloc`) should repatriate back to the
/// title's own allocator (`alloc` sitting free in `s.aside[alloc]`) so the pool-created spare
/// moves into `aside` (becoming trimmable) and subsequent resets take the `current == alloc` fast
/// path.
fn should_repatriate_owner_on_free_reset(
    s: &State,
    alloc: usize,
    current: usize,
    free: &HashSet<usize>,
) -> bool {
    current != alloc
        && s.aside.get(&alloc).is_some_and(|aside| aside.contains(&alloc))
        && (!s.backings.contains_key(&alloc) || free.contains(&alloc))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FastTitleReset {
    AlreadyResetting,
    Idle {
        has_own_aside: bool,
        has_any_aside: bool,
    },
    Slow,
}

/// Fast classification for `title_reset` when `a` still uses itself and has no active users,
/// submit pins, or GPU fence marks. Clears `idle_since` in place so callers avoid unlocking and
/// heap-allocating namespace/probe snapshots.
fn try_fast_title_reset_in(s: &mut State, a: usize) -> FastTitleReset {
    if s.resetting.contains_key(&a) {
        return FastTitleReset::AlreadyResetting;
    }
    let current = s.cur.get(&a).copied().unwrap_or(a);
    if current != a {
        return FastTitleReset::Slow;
    }
    let idle_without_marks = match s.backings.get_mut(&a) {
        None => true,
        Some(backing) => {
            if backing.users.is_empty() && backing.submit_pins == 0 && backing.marks.is_empty() {
                backing.idle_since = None;
                true
            } else {
                false
            }
        }
    };
    if !idle_without_marks {
        return FastTitleReset::Slow;
    }
    let has_own_aside = s.aside.get(&a).is_some_and(|v| !v.is_empty());
    let has_any_aside = has_own_aside || s.aside.values().any(|v| !v.is_empty());
    FastTitleReset::Idle { has_own_aside, has_any_aside }
}

/// The title resets its allocator `alloc`. `None`: reset it as it is (nothing holds a
/// recording on it, or this is off). `Some(hr)`: done here – the PC allocator in use was put
/// aside with its recordings and another one took its place.
///
/// What ended recordings left in unified memory is held per PC allocator
/// (`console_list::hold_until_reset`). It goes back here for the PC allocators of `alloc` whose
/// submits the GPU has passed – not for one put aside because the GPU still runs what was
/// recorded on it (#1358).
pub unsafe fn title_reset(alloc: *mut c_void) -> Option<HRESULT> {
    title_reset_with(alloc, |raw, has_own_aside| {
        if has_own_aside {
            reclaim_idle_aside(raw);
        } else {
            trim_idle_aside(false);
        }
    })
}

unsafe fn title_reset_with(
    alloc: *mut c_void,
    mut on_idle_aside: impl FnMut(*mut c_void, bool),
) -> Option<HRESULT> {
    if !enabled() {
        return None;
    }
    let a = alloc as usize;
    let mut initial_snapshot = {
        let mut g = STATE.lock().unwrap();
        let s = global_state(&mut g);
        match try_fast_title_reset_in(s, a) {
            FastTitleReset::AlreadyResetting => return Some(crate::util::E_FAIL),
            FastTitleReset::Idle { has_own_aside, has_any_aside } => {
                drop(g);
                if has_any_aside {
                    on_idle_aside(alloc, has_own_aside);
                }
                return None;
            }
            FastTitleReset::Slow => {
                let (mine, probes) = namespace_probes(s, a);
                let shared = s.types.get(&a).map(|&ty| shared_aside_probes(s, a, ty)).unwrap_or_default();
                Some((mine, probes, shared))
            }
        }
    };
    let claim = loop {
        let (mine, probes, shared) = match initial_snapshot.take() {
            Some(snapshot) => snapshot,
            None => {
                let mut g = STATE.lock().unwrap();
                let s = global_state(&mut g);
                if s.resetting.contains_key(&a) {
                    return Some(crate::util::E_FAIL);
                }
                let (mine, probes) = namespace_probes(s, a);
                let shared = s.types.get(&a).map(|&ty| shared_aside_probes(s, a, ty)).unwrap_or_default();
                (mine, probes, shared)
            }
        };
        let mut free: HashSet<_> = probes.iter().filter(|probe| unsafe { probe.free() }).map(|probe| probe.raw).collect();
        free.extend(shared.iter().filter_map(|(_, raw, probe)| {
            probe.as_ref().is_none_or(|probe| unsafe { probe.free() }).then_some(*raw)
        }));
        let mut g = STATE.lock().unwrap();
        let Some(s) = g.as_mut() else { return None };
        if !namespace_matches(s, a, &mine, &probes) {
            continue;
        }
        if s.resetting.contains_key(&a) {
            return Some(crate::util::E_FAIL);
        }
        let current = s.cur.get(&a).copied().unwrap_or(a);
        if !s.backings.contains_key(&current) || free.contains(&current) {
            if current == a {
                let retired = s.backings.get_mut(&current)
                    .map(|backing| {
                        backing.idle_since = None;
                        backing.marks.drain().map(|(_, (fence, _))| fence).collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                let has_own_aside = s.aside.get(&a).is_some_and(|v| !v.is_empty());
                let has_any_aside = has_own_aside || s.aside.values().any(|v| !v.is_empty());
                drop(g);
                drop(retired);
                drop(probes);
                if has_any_aside {
                    on_idle_aside(alloc, has_own_aside);
                }
                return None;
            }
            if should_repatriate_owner_on_free_reset(s, a, current, &free) {
                let raw = a as *mut c_void;
                let Some(owner) = ID3D12CommandAllocator::from_raw_borrowed(&raw).cloned() else { return Some(crate::util::E_FAIL) };
                let token = reserve_reset(s, a).unwrap();
                let needed = s.backings.get(&a).is_none_or(|backing| !backing.already_reset);
                break ResetClaim { alloc: a, current, token, mine, probes, work: ResetWork::Reset { owner, swap: true, needed } };
            }
            let raw = current as *mut c_void;
            let Some(owner) = ID3D12CommandAllocator::from_raw_borrowed(&raw).cloned() else { return Some(crate::util::E_FAIL) };
            let token = reserve_reset(s, a).unwrap();
            let needed = s.backings.get(&current).is_none_or(|backing| !backing.already_reset);
            break ResetClaim { alloc: a, current, token, mine, probes, work: ResetWork::Reset { owner, swap: false, needed } };
        }
        let Some(&ty) = s.types.get(&a) else { return Some(crate::util::E_FAIL) };
        if let Some(candidate) = pick_aside_candidate(s, a, &free) {
            let raw = candidate as *mut c_void;
            let Some(owner) = ID3D12CommandAllocator::from_raw_borrowed(&raw).cloned() else { return Some(crate::util::E_FAIL) };
            let token = reserve_reset(s, a).unwrap();
            let needed = s.backings.get(&candidate).is_none_or(|backing| !backing.already_reset);
            break ResetClaim { alloc: a, current, token, mine, probes, work: ResetWork::Reset { owner, swap: true, needed } };
        }
        if take_shared_aside(s, a, ty, &shared, &free) {
            // Restart so the transferred candidate participates in this namespace's snapshot and
            // reset token exactly like a spare it had always owned.
            continue;
        }
        let Some(owner) = ID3D12CommandAllocator::from_raw_borrowed(&alloc).cloned() else { return Some(crate::util::E_FAIL) };
        let token = reserve_reset(s, a).unwrap();
        break ResetClaim { alloc: a, current, token, mine, probes, work: ResetWork::Create { owner, ty } };
    };

    let ResetClaim { alloc, current, token, mine, probes, work } = claim;
    match work {
        ResetWork::Reset { owner, swap, needed } => {
            let candidate = owner.as_raw() as usize;
            let hr = if needed { run_reset(owner.as_raw(), |raw| super::real::reset_pc_allocator(raw)) } else { 0 };
            let mut retired = Vec::new();
            let result = {
                let mut g = STATE.lock().unwrap();
                let Some(s) = g.as_mut() else { return Some(crate::util::E_FAIL) };
                if hr >= 0 && commit_reset(s, alloc, current, candidate, token, &mine, &probes, swap, false, &mut retired) {
                    hr
                } else {
                    cancel_reset(s, alloc, token);
                    if hr < 0 { hr } else { crate::util::E_FAIL }
                }
            };
            drop(retired);
            drop(owner);
            if result >= 0 {
                reclaim_idle_aside(alloc as *mut c_void);
            }
            Some(result)
        }
        ResetWork::Create { owner, ty } => {
            let mut dev: Option<ID3D12Device> = None;
            let made: Result<ID3D12CommandAllocator, HRESULT> = match owner.GetDevice(&mut dev) {
                Err(error) => Err(error.code().0),
                Ok(()) => match dev {
                    Some(dev) => dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE(ty)).map_err(|error| error.code().0),
                    None => Err(crate::util::E_FAIL),
                },
            };
            let made = match made {
                Ok(made) => made,
                Err(error) => {
                    let mut g = STATE.lock().unwrap();
                    if let Some(s) = g.as_mut() { cancel_reset(s, alloc, token); }
                    return Some(error);
                }
            };
            let raw = made.into_raw();
            if !super::real::is_adopted(raw) {
                super::real::adopt(raw, super::real::Kind::CommandAllocator);
            }
            let mut retired = Vec::new();
            let committed = {
                let mut g = STATE.lock().unwrap();
                g.as_mut().is_some_and(|s| commit_reset(s, alloc, current, raw as usize, token, &mine, &probes, true, true, &mut retired))
            };
            drop(retired);
            drop(owner);
            if committed {
                reclaim_idle_aside(alloc as *mut c_void);
                Some(0)
            } else {
                drop(ID3D12CommandAllocator::from_raw(raw));
                Some(crate::util::E_FAIL)
            }
        }
    }
}

fn commit_reset(
    s: &mut State,
    alloc: usize,
    current: usize,
    candidate: usize,
    token: u64,
    mine: &[usize],
    probes: &[BackingProbe],
    swap: bool,
    created: bool,
    retired: &mut Vec<ID3D12Fence>,
) -> bool {
    if s.resetting.get(&alloc) != Some(&token) || !namespace_matches(s, alloc, mine, probes) {
        cancel_reset(s, alloc, token);
        return false;
    }
    if swap && !created {
        let Some(position) = s.aside.get(&alloc).and_then(|values| values.iter().position(|raw| *raw == candidate)) else {
            cancel_reset(s, alloc, token);
            return false;
        };
        s.aside.get_mut(&alloc).unwrap().remove(position);
    }
    if let Some(backing) = s.backings.get_mut(&candidate) {
        retired.extend(backing.marks.drain().map(|(_, (fence, _))| fence));
        backing.already_reset = true;
        backing.idle_since = None;
    }
    if !swap {
        cancel_reset(s, alloc, token);
        return true;
    }
    s.aside.entry(alloc).or_default().push(current);
    if let Some(old_backing) = s.backings.get_mut(&current) {
        stamp_idle_if_unused(old_backing);
    }
    if candidate == alloc {
        s.cur_remove(alloc);
    } else {
        s.cur_insert(alloc, candidate);
    }
    if created { s.made += 1; }
    s.swaps += 1;
    cancel_reset(s, alloc, token);
    if s.swaps.is_power_of_two() {
        let aside = aside_spare_count_in(s);
        crate::xlog_info!(
            "D3D12.X: {} allocator resets so far with recordings still held or on the GPU – another PC allocator took its place ({} made, {aside} put aside now)",
            s.swaps,
            s.made
        );
    }
    true
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod title_reset_fastpath_tests {
    #![cfg(feature = "t-d3d12x-misc")]
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn try_fast_title_reset_classifies_idle_resetting_and_slow_states() {
        let mut s = State::default();
        let alloc = 0x7ffe_c100usize;
        let other = 0x7ffe_c200usize;
        let spare = 0x7ffe_c300usize;
        let list = 0x7ffe_c400usize;
        let queue = 0x7ffe_c500usize;

        assert_eq!(
            try_fast_title_reset_in(&mut s, alloc),
            FastTitleReset::Idle { has_own_aside: false, has_any_aside: false },
        );

        let b = backing_mut(&mut s, alloc);
        b.idle_since = Some(Instant::now() - Duration::from_secs(10));
        assert_eq!(
            try_fast_title_reset_in(&mut s, alloc),
            FastTitleReset::Idle { has_own_aside: false, has_any_aside: false },
        );
        assert!(s.backings[&alloc].idle_since.is_none());

        s.aside.insert(other, Vec::new());
        assert_eq!(
            try_fast_title_reset_in(&mut s, alloc),
            FastTitleReset::Idle { has_own_aside: false, has_any_aside: false },
        );
        s.aside.get_mut(&other).unwrap().push(spare);
        assert_eq!(
            try_fast_title_reset_in(&mut s, alloc),
            FastTitleReset::Idle { has_own_aside: false, has_any_aside: true },
        );
        s.aside.insert(alloc, vec![spare]);
        assert_eq!(
            try_fast_title_reset_in(&mut s, alloc),
            FastTitleReset::Idle { has_own_aside: true, has_any_aside: true },
        );

        s.cur.insert(alloc, other);
        assert_eq!(try_fast_title_reset_in(&mut s, alloc), FastTitleReset::Slow);
        s.cur.remove(&alloc);

        s.backings.get_mut(&alloc).unwrap().users.insert(list);
        assert_eq!(try_fast_title_reset_in(&mut s, alloc), FastTitleReset::Slow);
        s.backings.get_mut(&alloc).unwrap().users.clear();

        s.backings.get_mut(&alloc).unwrap().submit_pins = 1;
        assert_eq!(try_fast_title_reset_in(&mut s, alloc), FastTitleReset::Slow);
        s.backings.get_mut(&alloc).unwrap().submit_pins = 0;

        let (receipt, _) = submission_receipt_for_test(0, 1);
        s.backings
            .get_mut(&alloc)
            .unwrap()
            .marks
            .insert(queue, (receipt.marker.fence.clone(), 1));
        assert_eq!(try_fast_title_reset_in(&mut s, alloc), FastTitleReset::Slow);
        s.backings.get_mut(&alloc).unwrap().marks.clear();

        let _token = reserve_reset(&mut s, alloc).expect("reserve reset");
        assert_eq!(try_fast_title_reset_in(&mut s, alloc), FastTitleReset::AlreadyResetting);
    }

    #[test]
    fn title_reset_with_fastpath_clears_idle_since_and_skips_slow_path() {
        if !enabled() {
            return;
        }
        let alloc = 0x7ffe_c900usize;
        struct Cleanup(usize);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let mut g = STATE.lock().unwrap();
                if let Some(s) = g.as_mut() {
                    s.backings.remove(&self.0);
                    s.resetting.remove(&self.0);
                    s.cur_remove(self.0);
                    s.types.remove(&self.0);
                    s.aside.remove(&self.0);
                }
            }
        }
        let _cleanup = Cleanup(alloc);

        {
            let mut g = STATE.lock().unwrap();
            let s = global_state(&mut g);
            let b = backing_mut(s, alloc);
            b.idle_since = Some(Instant::now() - Duration::from_secs(5));
        }

        let mut observed_own_aside = None;
        let res = unsafe {
            title_reset_with(alloc as *mut c_void, |raw, own_aside| {
                assert_eq!(raw as usize, alloc);
                observed_own_aside = Some(own_aside);
            })
        };
        assert_eq!(res, None);
        if let Some(own) = observed_own_aside {
            assert!(!own, "synthetic allocator has no own aside spares");
        }

        {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            assert!(s.backings[&alloc].idle_since.is_none());
            assert!(!s.cur.contains_key(&alloc));
            assert!(!s.resetting.contains_key(&alloc));
            let _token = reserve_reset(s, alloc).expect("reserve reset");
        }

        let mut called_when_resetting = false;
        let res_busy = unsafe {
            title_reset_with(alloc as *mut c_void, |_, _| {
                called_when_resetting = true;
            })
        };
        assert_eq!(res_busy, Some(crate::util::E_FAIL));
        assert!(!called_when_resetting);
    }

    #[test]
    fn try_claim_normal_trim_slot_throttles_until_interval_and_allows_single_winner() {
        let last_ms = AtomicU64::new(0);
        let interval = 1500;

        // First claim succeeds from sentinel 0.
        assert!(try_claim_normal_trim_slot(&last_ms, 1, interval));
        assert_eq!(last_ms.load(Ordering::Relaxed), 1);

        // Claims before `interval` elapsed are rejected without advancing `last_ms`.
        assert!(!try_claim_normal_trim_slot(&last_ms, 1 + 1499, interval));
        assert_eq!(last_ms.load(Ordering::Relaxed), 1);

        // Claim at exactly `interval` succeeds.
        assert!(try_claim_normal_trim_slot(&last_ms, 1 + interval, interval));
        assert_eq!(last_ms.load(Ordering::Relaxed), 1 + interval);

        // Multi-thread contention at the same eligible `now_ms`: strictly one winner.
        let gate = std::sync::Arc::new(std::sync::Barrier::new(8));
        let wins = std::sync::Arc::new(AtomicUsize::new(0));
        let slot = std::sync::Arc::new(AtomicU64::new(100));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let gate = std::sync::Arc::clone(&gate);
            let wins = std::sync::Arc::clone(&wins);
            let slot = std::sync::Arc::clone(&slot);
            handles.push(std::thread::spawn(move || {
                gate.wait();
                if try_claim_normal_trim_slot(&slot, 100 + interval, interval) {
                    wins.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(wins.load(Ordering::Relaxed), 1);
        assert_eq!(slot.load(Ordering::Relaxed), 100 + interval);
    }
}

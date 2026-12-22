use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::Duration;

use super::super::used_journal::Journal;

/// Default cap on earlier-run preloaded pipelines under Wine (`UCL_PSO_PRELOAD_CAP`).
/// Prevents a modest set of earlier shader-set keys from multiplying across hundreds of
/// blend/depth/RTV state variants and consuming hundreds of MiB of unified VRAM at startup.
pub(super) const WINE_PRELOAD_CAP: usize = 256;

/// Default minimum available physical RAM required to keep running background ranked
/// preloads (`768 MiB`, aligned with `CACHED_BLOB_COMPILES` `768/1024 MiB` hysteresis;
/// overridable via `UCL_PRELOAD_MIN_AVAIL_MB`).
pub(super) const PRELOAD_MIN_AVAIL_PHYS: u64 = 768 << 20;
/// Minimum free system commit (`4 GiB`) required to keep running background ranked preloads or
/// speculative `UCL_PSO_AHEAD` backlog builds.
pub(super) const PRELOAD_MIN_AVAIL_COMMIT: u64 = 4 << 30;
/// Maximum system commit percentage allowed for background ranked preloads (`85%`).
pub(super) const PRELOAD_MAX_COMMIT_PCT: u64 = 85;
/// Minimum available physical RAM required to run speculative `UCL_PSO_AHEAD` backlog builds
/// (`768 MiB`, aligned with `CACHED_BLOB_COMPILES` `768/1024 MiB` hysteresis).
pub(super) const AHEAD_MIN_AVAIL_PHYS: u64 = 768 << 20;

fn explicit_preload_min_avail_phys() -> Option<u64> {
    static MIN_BYTES: OnceLock<Option<u64>> = OnceLock::new();
    *MIN_BYTES.get_or_init(|| {
        std::env::var("UCL_PRELOAD_MIN_AVAIL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mb| mb << 20)
    })
}

/// Pure headroom predicate for ranked PSO preloads with explicit minimum physical RAM floor.
#[cfg(test)]
pub(super) fn preload_headroom_ok_with_min(
    avail_phys: Option<u64>,
    commit_used: u64,
    commit_limit: u64,
    min_avail_phys: u64,
) -> bool {
    preload_headroom_ok_with_hysteresis(false, avail_phys, commit_used, commit_limit, min_avail_phys)
}

/// Pure headroom predicate for ranked PSO preloads aligned with the `768/1024 MiB` + `4/5 GiB`
/// RAM/VRAM hysteresis latch (`ram_throttled`):
/// - Pauses immediately whenever `ram_throttled` is active (RAM hysteresis or hard VRAM reclaim).
/// - Always enforces system commit ceilings (`commit_pct < 85%` AND `avail_commit >= 4 GiB` when
///   `commit_limit > 0`) so preloads cannot exhaust commit or push the host into OOM.
/// - Requires `avail_phys >= min_avail_phys` (`768 MiB` by default, or `UCL_PRELOAD_MIN_AVAIL_MB`).
pub(super) fn preload_headroom_ok_with_hysteresis(
    ram_throttled: bool,
    avail_phys: Option<u64>,
    commit_used: u64,
    commit_limit: u64,
    min_avail_phys: u64,
) -> bool {
    if ram_throttled {
        return false;
    }
    if commit_limit > 0 {
        let commit_free = commit_limit.saturating_sub(commit_used);
        if commit_used.saturating_mul(100) >= commit_limit.saturating_mul(PRELOAD_MAX_COMMIT_PCT)
            || commit_free < PRELOAD_MIN_AVAIL_COMMIT
        {
            return false;
        }
    }
    avail_phys.is_none_or(|avail| avail >= min_avail_phys)
}

/// Pure headroom predicate for speculative `UCL_PSO_AHEAD` backlog builds aligned with the same
/// `768/1024 MiB` + `4/5 GiB` hysteresis latch and commit ceilings.
#[cfg(test)]
pub(super) fn ahead_headroom_ok_with_hysteresis(
    ram_throttled: bool,
    avail_phys: Option<u64>,
    commit_used: u64,
    commit_limit: u64,
) -> bool {
    preload_headroom_ok_with_hysteresis(
        ram_throttled,
        avail_phys,
        commit_used,
        commit_limit,
        AHEAD_MIN_AVAIL_PHYS,
    )
}

/// Pure headroom predicate for ranked PSO preloads combining RAM/VRAM hysteresis (`ram_throttled`),
/// active pipeline pressure eviction (`pressure_evicting` + `eviction_avail_enter_bytes`), system
/// commit ceilings, and physical RAM floor:
/// - Denies immediately whenever `pressure_evicting` is `true` (including local-VRAM-only pressure
///   and inside the host-RAM eviction hysteresis band where `avail_phys` is still recovering).
/// - Otherwise enforces `min_avail_phys.max(eviction_avail_enter_bytes.unwrap_or(0))` so active
///   eviction policy never races speculative preloads between 2 s pressure turns.
pub(super) fn preload_headroom_ok_with_policy(
    ram_throttled: bool,
    pressure_evicting: bool,
    eviction_avail_enter_bytes: Option<u64>,
    avail_phys: Option<u64>,
    commit_used: u64,
    commit_limit: u64,
    min_avail_phys: u64,
) -> bool {
    if pressure_evicting {
        return false;
    }
    let effective_min_avail = min_avail_phys.max(eviction_avail_enter_bytes.unwrap_or(0));
    preload_headroom_ok_with_hysteresis(
        ram_throttled,
        avail_phys,
        commit_used,
        commit_limit,
        effective_min_avail,
    )
}

/// Pure headroom predicate for speculative `UCL_PSO_AHEAD` backlog builds combining RAM/VRAM
/// hysteresis and active pipeline pressure eviction policy.
pub(super) fn ahead_headroom_ok_with_policy(
    ram_throttled: bool,
    pressure_evicting: bool,
    eviction_avail_enter_bytes: Option<u64>,
    avail_phys: Option<u64>,
    commit_used: u64,
    commit_limit: u64,
) -> bool {
    preload_headroom_ok_with_policy(
        ram_throttled,
        pressure_evicting,
        eviction_avail_enter_bytes,
        avail_phys,
        commit_used,
        commit_limit,
        AHEAD_MIN_AVAIL_PHYS,
    )
}

/// Pure headroom predicate for speculative `UCL_PSO_AHEAD` backlog builds (unthrottled latch).
#[cfg(test)]
pub(super) fn ahead_headroom_ok_for(
    avail_phys: Option<u64>,
    commit_used: u64,
    commit_limit: u64,
) -> bool {
    ahead_headroom_ok_with_hysteresis(false, avail_phys, commit_used, commit_limit)
}

/// Pure headroom predicate for ranked PSO preloads using the default floor (`PRELOAD_MIN_AVAIL_PHYS`).
#[cfg(test)]
pub(super) fn preload_headroom_ok_for(avail_phys: Option<u64>, commit_used: u64, commit_limit: u64) -> bool {
    preload_headroom_ok_with_min(avail_phys, commit_used, commit_limit, PRELOAD_MIN_AVAIL_PHYS)
}

/// Cached `(avail_phys, commit_used, commit_limit)` bytes sampled at most every 100 ms.
fn cached_host_memory() -> Option<(u64, u64, u64)> {
    const TTL: Duration = Duration::from_millis(100);
    static CACHE: Mutex<Option<(std::time::Instant, (u64, u64, u64))>> = Mutex::new(None);
    let now = std::time::Instant::now();
    if let Ok(g) = CACHE.lock() {
        if let Some((at, vals)) = *g {
            if now.saturating_duration_since(at) < TTL {
                return Some(vals);
            }
        }
    }
    let sample = unsafe {
        use windows_sys::Win32::System::ProcessStatus::{K32GetPerformanceInfo, PERFORMANCE_INFORMATION};
        let mut p: PERFORMANCE_INFORMATION = std::mem::zeroed();
        p.cb = std::mem::size_of_val(&p) as u32;
        if K32GetPerformanceInfo(&mut p, p.cb) == 0 {
            return None;
        }
        let page = p.PageSize as u64;
        (
            p.PhysicalAvailable as u64 * page,
            p.CommitTotal as u64 * page,
            p.CommitLimit as u64 * page,
        )
    };
    if let Ok(mut g) = CACHE.lock() {
        *g = Some((now, sample));
    }
    Some(sample)
}

#[cfg(test)]
static FORCE_PRELOAD_HEADROOM_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
pub(super) fn set_force_preload_headroom_off(off: bool) {
    FORCE_PRELOAD_HEADROOM_OFF.store(off, Ordering::SeqCst);
}

/// Whether the direct-memory governor permits speculative PSO preload / build-ahead work.
/// Pauses speculative compiles at `Soft` and above so driver shader allocations and worker
/// stacks yield direct memory before reaching `Hard`/`Critical`.
pub(super) fn dmem_allows_speculative_pso(level: super::super::governor::Level) -> bool {
    level < super::super::governor::Level::Soft
}

/// Whether live host RAM and commit headroom allow background ranked PSO preloads to continue.
pub(super) fn preload_memory_headroom_ok() -> bool {
    #[cfg(test)]
    if FORCE_PRELOAD_HEADROOM_OFF.load(Ordering::SeqCst) {
        return false;
    }
    if !dmem_allows_speculative_pso(super::super::governor::level()) {
        return false;
    }
    let pressure_evicting = super::pressure_evicting_active();
    if pressure_evicting {
        return false;
    }
    if cfg!(test) {
        return true;
    }
    let (ram_throttled, min_avail) = match explicit_preload_min_avail_phys() {
        Some(custom) => (super::super::vram::hard_reclaim_active(), custom),
        None => (super::super::real::cached_blob_ram_throttled(), PRELOAD_MIN_AVAIL_PHYS),
    };
    let eviction_enter = super::eviction_avail_enter_bytes();
    match cached_host_memory() {
        Some((avail_phys, commit_used, commit_limit)) => preload_headroom_ok_with_policy(
            ram_throttled,
            pressure_evicting,
            eviction_enter,
            Some(avail_phys),
            commit_used,
            commit_limit,
            min_avail,
        ),
        None => preload_headroom_ok_with_policy(
            ram_throttled,
            pressure_evicting,
            eviction_enter,
            None,
            0,
            0,
            min_avail,
        ),
    }
}

/// Whether live host RAM and system commit headroom allow speculative `UCL_PSO_AHEAD` backlog builds.
pub(super) fn ahead_phys_headroom_ok() -> bool {
    if !dmem_allows_speculative_pso(super::super::governor::level()) {
        return false;
    }
    let pressure_evicting = super::pressure_evicting_active();
    if pressure_evicting {
        return false;
    }
    if cfg!(test) {
        return true;
    }
    let ram_throttled = super::super::real::cached_blob_ram_throttled();
    let eviction_enter = super::eviction_avail_enter_bytes();
    match cached_host_memory() {
        Some((avail_phys, commit_used, commit_limit)) => ahead_headroom_ok_with_policy(
            ram_throttled,
            pressure_evicting,
            eviction_enter,
            Some(avail_phys),
            commit_used,
            commit_limit,
        ),
        None => ahead_headroom_ok_with_policy(
            ram_throttled,
            pressure_evicting,
            eviction_enter,
            None,
            0,
            0,
        ),
    }
}

/// Log process private commit + host memory headroom at ranked-preload phase transitions so runs
/// directly measure the private-RAM footprint of preloaded resident PSOs.
pub(super) fn log_preload_memory_snapshot(stage: &str, built: usize) {
    if cfg!(test) {
        return;
    }
    let priv_mb = super::super::memory_report::process_commit().map_or(0, |b| b >> 20);
    let (avail_mb, commit_mb, limit_mb) = cached_host_memory()
        .map_or((0, 0, 0), |(p, c, l)| (p >> 20, c >> 20, l >> 20));
    let pct = if limit_mb > 0 { commit_mb.saturating_mul(100) / limit_mb } else { 0 };
    crate::xlog_info!(
        "D3D12.X: ranked preload {stage}: built={built}, process_private={priv_mb} MB, avail_phys={avail_mb} MB, sys_commit={commit_mb}/{limit_mb} MB ({pct}%)"
    );
}

/// Default cap on earlier-run preloaded pipelines on Windows (`UCL_PSO_PRELOAD_CAP`).
/// Strictly bounded by `RankedPreloadBudget` + exact `used-graphics-pipelines.bin` recipes AND
/// live host memory headroom (`sys_commit < 85%`, `avail_commit >= 4 GiB`, `avail_phys >= 384 MiB`)
/// so previously used pipelines preload at the menu while commit headroom is abundant (~30 ms/blob)
/// without ever exhausting system commit or pushing a 16 GiB host into OOM.
pub(super) const WINDOWS_PRELOAD_CAP: usize = 2048;
/// Scaled Windows preload cap on `<= 6 GiB` GPUs when `UCL_PSO_TIGHT_VRAM_EVICT=1` (opt-in default
/// OFF) and `UCL_PSO_PRELOAD_CAP` is not explicitly configured.
pub(super) const TIGHT_VRAM_WINDOWS_PRELOAD_CAP: usize = 256;
/// Dedicated/local VRAM threshold (`<= 6 GiB`) at or below which tight-VRAM preload scaling applies.
pub(super) const TIGHT_VRAM_PRELOAD_BYTES: u64 = 6 << 30;

/// Rank-ordered preload budget precomputed from `used-pipelines.txt` and
/// `used-graphics-pipelines.bin` on Windows (`!under_wine`). Reserves at most `cap` exact
/// pipelines in two rank-ordered passes: first one slot per shader-set key (first recorded
/// recipe or key slot) so a single early key with many accumulated variants cannot starve
/// ranks 1+, then any remaining slots filled with additional recorded recipes in rank order.
#[derive(Default)]
pub(super) struct RankedPreloadBudget {
    admitted_recipes: HashSet<u64>,
    admitted_keys: HashSet<u64>,
}

impl RankedPreloadBudget {
    pub(super) fn build(
        earlier: &HashMap<u64, usize>,
        recipes_by_key: &HashMap<u64, Vec<u64>>,
        cap: usize,
    ) -> Self {
        let mut budget = Self::default();
        if cap == 0 || cap == usize::MAX || earlier.is_empty() {
            return budget;
        }
        let mut ranked: Vec<(usize, u64)> = earlier.iter().map(|(&key, &rank)| (rank, key)).collect();
        ranked.sort_unstable_by_key(|&(rank, _)| rank);
        let mut reserved = 0usize;

        // Pass 1: give each key in ascending rank order its first slot so a rank-0 key with
        // hundreds of historical state variants in used-graphics-pipelines.bin cannot take the
        // entire cap and starve boot/menu keys at ranks 1+.
        for &(_, key) in &ranked {
            if reserved >= cap {
                return budget;
            }
            if let Some(recipes) = recipes_by_key.get(&key).filter(|r| !r.is_empty()) {
                if let Some(&first) = recipes.first() {
                    if budget.admitted_recipes.insert(first) {
                        reserved += 1;
                    }
                }
            } else if budget.admitted_keys.insert(key) {
                reserved += 1;
            }
        }

        // Pass 2: if slots remain after every earlier key received its first slot, fill with
        // additional recorded recipes in ascending rank order.
        for &(_, key) in &ranked {
            if reserved >= cap {
                break;
            }
            if let Some(recipes) = recipes_by_key.get(&key) {
                for &recipe_id in recipes.iter().skip(1) {
                    if reserved >= cap {
                        break;
                    }
                    if budget.admitted_recipes.insert(recipe_id) {
                        reserved += 1;
                    }
                }
            }
        }
        budget
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct PreloadAdmissionStats {
    pub(super) admitted: usize,
    pub(super) skipped_rank: usize,
    pub(super) skipped_recipe: usize,
    pub(super) skipped_duplicate: usize,
    pub(super) skipped_cap: usize,
    pub(super) cap: usize,
}

impl PreloadAdmissionStats {
    pub(super) fn skipped(self) -> usize {
        self.skipped_rank
            .saturating_add(self.skipped_recipe)
            .saturating_add(self.skipped_duplicate)
            .saturating_add(self.skipped_cap)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PreloadDecision {
    Admitted,
    SkippedRank,
    SkippedRecipe,
    SkippedDuplicate,
    SkippedCap,
}

struct Used {
    earlier: RwLock<HashMap<u64, usize>>,
    earlier_recipes: RwLock<HashSet<u64>>,
    budget: RwLock<RankedPreloadBudget>,
    now: Journal,
    /// the shaders of each set made in this run, by the set's key; the shaders of the sets
    /// used so far and `used-shaders.txt`, where they are kept for the next run
    parts: Mutex<std::collections::HashMap<u64, Vec<u64>>>,
    shaders: Mutex<(HashSet<u64>, Option<std::fs::File>)>,
    preloaded_keys: Mutex<HashSet<u64>>,
    preloaded_recipes: Mutex<HashSet<u64>>,
    preloaded_total: AtomicUsize,
    preload_admitted: AtomicUsize,
    preload_skipped_rank: AtomicUsize,
    preload_skipped_recipe: AtomicUsize,
    preload_skipped_duplicate: AtomicUsize,
    preload_skipped_cap: AtomicUsize,
}

static U: OnceLock<Used> = OnceLock::new();

/// The keys in a `used-pipelines.txt` (lines that are not a hexadecimal key are passed over).
pub fn parse(text: &str) -> HashSet<u64> {
    parse_ranked(text).into_keys().collect()
}

/// First occurrence order of the valid, nonzero keys in a `used-pipelines.txt`.
pub fn parse_ranked(text: &str) -> HashMap<u64, usize> {
    let mut ranked = HashMap::new();
    for key in text.lines().filter_map(|line| u64::from_str_radix(line.trim(), 16).ok()).filter(|&key| key != 0) {
        let rank = ranked.len();
        ranked.entry(key).or_insert(rank);
    }
    ranked
}

pub(super) fn preload_cap_default_for_vram(
    under_wine: bool,
    tight_vram_evict: bool,
    local_vram_bytes: Option<u64>,
) -> usize {
    if under_wine {
        WINE_PRELOAD_CAP
    } else if tight_vram_evict
        && local_vram_bytes.is_some_and(|b| b > 0 && b <= TIGHT_VRAM_PRELOAD_BYTES)
    {
        TIGHT_VRAM_WINDOWS_PRELOAD_CAP
    } else {
        WINDOWS_PRELOAD_CAP
    }
}

pub(super) fn preload_cap_for_vram(
    v: Option<&str>,
    under_wine: bool,
    tight_vram_evict: bool,
    local_vram_bytes: Option<u64>,
) -> usize {
    if let Some(raw) = v.map(str::trim).filter(|s| !s.is_empty()) {
        if raw.eq_ignore_ascii_case("all") || raw.eq_ignore_ascii_case("unlimited") {
            return usize::MAX;
        }
        if let Ok(n) = raw.parse::<usize>() {
            return n;
        }
    }
    preload_cap_default_for_vram(under_wine, tight_vram_evict, local_vram_bytes)
}

#[cfg(test)]
pub(super) fn preload_cap_for(v: Option<&str>, under_wine: bool) -> usize {
    preload_cap_for_vram(v, under_wine, false, None)
}

fn tight_vram_local_bytes_if_enabled() -> Option<u64> {
    if crate::util::under_wine() || !super::tight_vram_evict_enabled() {
        return None;
    }
    super::super::memory_report::active_device_dedicated_vram_bytes()
        .or_else(|| super::super::memory_report::local_vram_budget_for(None))
}

fn preload_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let env = std::env::var("UCL_PSO_PRELOAD_CAP").ok();
        let under_wine = crate::util::under_wine();
        let tight_vram = super::tight_vram_evict_enabled();
        let local_bytes = if env.as_deref().map(str::trim).is_some_and(|s| !s.is_empty()) {
            None
        } else {
            tight_vram_local_bytes_if_enabled()
        };
        preload_cap_for_vram(env.as_deref(), under_wine, tight_vram, local_bytes)
    })
}

pub(super) fn preload_cap_label() -> String {
    let cap = preload_cap();
    let default = preload_cap_default_for_vram(
        crate::util::under_wine(),
        super::tight_vram_evict_enabled(),
        tight_vram_local_bytes_if_enabled(),
    );
    if cap == usize::MAX {
        format!("uncapped (default {default})")
    } else {
        format!("{cap} (default {default})")
    }
}

fn preload_all_variants() -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    *ALL.get_or_init(|| std::env::var("UCL_PSO_PRELOAD").is_ok_and(|v| v.trim().eq_ignore_ascii_case("all")))
}

fn get() -> &'static Used {
    U.get_or_init(|| {
        // (a test neither reads nor writes the user's file)
        if cfg!(test) {
            return Used {
                earlier: RwLock::new(HashMap::new()),
                earlier_recipes: RwLock::new(HashSet::new()),
                budget: RwLock::new(RankedPreloadBudget::default()),
                now: Journal::memory(HashSet::new()),
                parts: Default::default(),
                shaders: Mutex::new((HashSet::new(), None)),
                preloaded_keys: Default::default(),
                preloaded_recipes: Default::default(),
                preloaded_total: AtomicUsize::new(0),
                preload_admitted: AtomicUsize::new(0),
                preload_skipped_rank: AtomicUsize::new(0),
                preload_skipped_recipe: AtomicUsize::new(0),
                preload_skipped_duplicate: AtomicUsize::new(0),
                preload_skipped_cap: AtomicUsize::new(0),
            };
        }
        let path = crate::gpu::recomp::dxc::cache_dir().join(super::used_pipelines_name());
        let earlier = parse_ranked(&std::fs::read_to_string(&path).unwrap_or_default());
        let mut earlier_recipes = HashSet::new();
        let mut recipes_by_key: HashMap<u64, Vec<u64>> = HashMap::new();
        if !earlier.is_empty() {
            for entry in super::super::gfx_records::read(&super::super::gfx_records::path()) {
                let id = super::super::gfx_records::payload_key(&entry);
                if id == 0 {
                    continue;
                }
                if earlier_recipes.insert(id) {
                    if let Some(key) = super::super::gfx_records::payload_shader_set_key(&entry) {
                        if earlier.contains_key(&key) {
                            recipes_by_key.entry(key).or_default().push(id);
                        }
                    }
                }
            }
        }
        let budget = if !crate::util::under_wine() {
            RankedPreloadBudget::build(&earlier, &recipes_by_key, preload_cap())
        } else {
            RankedPreloadBudget::default()
        };
        if !earlier.is_empty() {
            let cap_label = preload_cap_label();
            let ahead_label = super::ahead_cap_label();
            if !earlier_recipes.is_empty() {
                crate::xlog_info!(
                    "D3D12.X: the pipelines of {} shader sets ({} exact graphics recipes, preload cap {cap_label}, build-ahead {ahead_label}) an earlier run used are built ahead of their first use",
                    earlier.len(),
                    earlier_recipes.len()
                );
            } else {
                crate::xlog_info!(
                    "D3D12.X: the pipelines of {} shader sets (preload cap {cap_label}, build-ahead {ahead_label}) an earlier run used are built ahead of their first use",
                    earlier.len()
                );
            }
        }
        let now = Journal::file(path.clone(), earlier.keys().copied().collect());
        let shaders_path = path.with_file_name(super::used_shaders_name());
        let shaders = parse(&std::fs::read_to_string(&shaders_path).unwrap_or_default());
        let shaders_file = std::fs::OpenOptions::new().create(true).append(true).open(&shaders_path).ok();
        Used {
            now,
            earlier: RwLock::new(earlier),
            earlier_recipes: RwLock::new(earlier_recipes),
            budget: RwLock::new(budget),
            parts: Default::default(),
            shaders: Mutex::new((shaders, shaders_file)),
            preloaded_keys: Default::default(),
            preloaded_recipes: Default::default(),
            preloaded_total: AtomicUsize::new(0),
            preload_admitted: AtomicUsize::new(0),
            preload_skipped_rank: AtomicUsize::new(0),
            preload_skipped_recipe: AtomicUsize::new(0),
            preload_skipped_duplicate: AtomicUsize::new(0),
            preload_skipped_cap: AtomicUsize::new(0),
        }
    })
}

pub fn shutdown(timeout: Duration) {
    if let Some(used) = U.get() {
        let _ = used.now.shutdown_bounded(timeout);
    }
}

/// First-use rank when an earlier run used a pipeline of these shaders.
pub fn rank(key: u64) -> Option<usize> {
    (key != 0).then(|| get().earlier.read().unwrap().get(&key).copied()).flatten()
}

fn try_claim_preload_slot(total: &AtomicUsize, cap: usize) -> bool {
    cap == usize::MAX
        || total.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n < cap).then_some(n + 1)).is_ok()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decide_preload_for(
    under_wine: bool,
    preload_all: bool,
    compute: bool,
    key: u64,
    recipe_id: u64,
    has_earlier_recipes: bool,
    recipe_matches: bool,
    cap: usize,
    budget: Option<&RankedPreloadBudget>,
    claimed_keys: &Mutex<HashSet<u64>>,
    claimed_recipes: &Mutex<HashSet<u64>>,
    total: &AtomicUsize,
) -> PreloadDecision {
    if preload_all {
        if cap == 0 {
            return PreloadDecision::SkippedCap;
        }
        return if try_claim_preload_slot(total, cap) {
            PreloadDecision::Admitted
        } else {
            PreloadDecision::SkippedCap
        };
    }
    // Under Wine (PS5 / unified-memory hosts), keep the exact creation-order cap without rank
    // cutoffs so the Wine path is unchanged.
    if under_wine {
        if cap == 0 {
            return PreloadDecision::SkippedCap;
        }
        if !compute && recipe_id != 0 && has_earlier_recipes {
            if !recipe_matches {
                return PreloadDecision::SkippedRecipe;
            }
            if !claimed_recipes.lock().unwrap().insert(recipe_id) {
                return PreloadDecision::SkippedDuplicate;
            }
        } else if !claimed_keys.lock().unwrap().insert(key) {
            return PreloadDecision::SkippedDuplicate;
        }
        return if try_claim_preload_slot(total, cap) {
            PreloadDecision::Admitted
        } else {
            PreloadDecision::SkippedCap
        };
    }
    // On Windows, shader-set keys can match hundreds of unused blend/depth/RTV state permutations.
    // Filter exact recipes and duplicates first, then admit only pipelines whose slot was
    // pre-reserved in ascending first-use rank order (`RankedPreloadBudget`) so boot/menu recipes
    // (lowest ranks) never lose their slot to higher-ranked world pipelines created earlier.
    let use_recipe = !compute && recipe_id != 0 && has_earlier_recipes;
    if use_recipe {
        if !recipe_matches {
            return PreloadDecision::SkippedRecipe;
        }
        if !claimed_recipes.lock().unwrap().insert(recipe_id) {
            return PreloadDecision::SkippedDuplicate;
        }
    } else if !claimed_keys.lock().unwrap().insert(key) {
        return PreloadDecision::SkippedDuplicate;
    }
    if cap == 0 {
        return PreloadDecision::SkippedCap;
    }
    if cap == usize::MAX {
        return PreloadDecision::Admitted;
    }
    let in_budget = budget.is_some_and(|b| {
        if use_recipe {
            if b.admitted_recipes.contains(&recipe_id) {
                true
            } else if b.admitted_keys.contains(&key) {
                // Records whose serialized shader-set key differs from the runtime stream key
                // (e.g. mesh streams recorded MS-then-PS when the runtime stream is PS-before-MS)
                // have no entry under `key` in `recipes_by_key`, so Pass 1 reserved a key slot
                // in `admitted_keys`. Admit at most one exact matching recipe into that key slot
                // so the total remains strictly bounded by `cap`.
                claimed_keys.lock().unwrap().insert(key)
            } else {
                false
            }
        } else {
            b.admitted_keys.contains(&key)
        }
    });
    if in_budget {
        PreloadDecision::Admitted
    } else {
        PreloadDecision::SkippedRank
    }
}

/// Whether a pipeline matching `rank(key)` should be scheduled for preload on this host.
pub(super) fn allow_preload(compute: bool, key: u64, recipe_id: u64, _rank: usize) -> PreloadDecision {
    let u = get();
    let (has_earlier_recipes, recipe_matches) = if !compute && recipe_id != 0 {
        let g = u.earlier_recipes.read().unwrap();
        (!g.is_empty(), g.contains(&recipe_id))
    } else {
        (false, false)
    };
    let under_wine = crate::util::under_wine();
    let cap = preload_cap();
    let budget_guard = (!under_wine && cap > 0 && cap != usize::MAX).then(|| u.budget.read().unwrap());
    let decision = decide_preload_for(
        under_wine,
        preload_all_variants(),
        compute,
        key,
        recipe_id,
        has_earlier_recipes,
        recipe_matches,
        cap,
        budget_guard.as_deref(),
        &u.preloaded_keys,
        &u.preloaded_recipes,
        &u.preloaded_total,
    );
    match decision {
        PreloadDecision::Admitted => { u.preload_admitted.fetch_add(1, Ordering::Relaxed); }
        PreloadDecision::SkippedRank => { u.preload_skipped_rank.fetch_add(1, Ordering::Relaxed); }
        PreloadDecision::SkippedRecipe => { u.preload_skipped_recipe.fetch_add(1, Ordering::Relaxed); }
        PreloadDecision::SkippedDuplicate => { u.preload_skipped_duplicate.fetch_add(1, Ordering::Relaxed); }
        PreloadDecision::SkippedCap => { u.preload_skipped_cap.fetch_add(1, Ordering::Relaxed); }
    }
    decision
}

pub(super) fn preload_admission_stats() -> PreloadAdmissionStats {
    let Some(u) = U.get() else {
        return PreloadAdmissionStats::default();
    };
    PreloadAdmissionStats {
        admitted: u.preload_admitted.load(Ordering::Relaxed),
        skipped_rank: u.preload_skipped_rank.load(Ordering::Relaxed),
        skipped_recipe: u.preload_skipped_recipe.load(Ordering::Relaxed),
        skipped_duplicate: u.preload_skipped_duplicate.load(Ordering::Relaxed),
        skipped_cap: u.preload_skipped_cap.load(Ordering::Relaxed),
        cap: preload_cap(),
    }
}

/// A pipeline of these shaders is used now: kept for the next run.
pub fn note(key: u64) {
    if key == 0 {
        return;
    }
    get().now.note(key);
    // its shaders, each once (also those of a set an earlier run used: the list of
    // shaders is younger than the list of sets)
    let parts = get().parts.lock().unwrap().get(&key).cloned().unwrap_or_default();
    let mut g = get().shaders.lock().unwrap();
    for part in parts {
        if g.0.insert(part) {
            if let Some(f) = g.1.as_mut() {
                let _ = writeln!(f, "{part:016x}");
            }
        }
    }
}

/// The shaders of the set `key`, each by its own key (`real::shader_key`).
pub fn parts(key: u64, shaders: Vec<u64>) {
    if key != 0 {
        get().parts.lock().unwrap().entry(key).or_insert(shaders);
    }
}

/// (tests) This run used the shader `key`.
#[cfg(test)]
pub fn shader_noted(key: u64) -> bool {
    get().shaders.lock().unwrap().0.contains(&key)
}

/// (tests) This run used a pipeline of these shaders.
#[cfg(test)]
pub fn noted(key: u64) -> bool {
    get().now.contains(key)
}

#[cfg(test)]
pub fn earlier_run_used(key: u64) {
    let u = get();
    let mut earlier = u.earlier.write().unwrap();
    let rank = earlier.len();
    let effective_rank = *earlier.entry(key).or_insert(rank);
    if !crate::util::under_wine() {
        let cap = preload_cap();
        if cap > 0 && cap != usize::MAX && effective_rank < cap {
            u.budget.write().unwrap().admitted_keys.insert(key);
        }
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::*;

    #[test]
    fn windows_preload_cap_defaults_to_2048_and_env_override_scales_ranked_budget() {
        assert_eq!(WINDOWS_PRELOAD_CAP, 2048);
        assert_eq!(WINE_PRELOAD_CAP, 256);
        assert_eq!(preload_cap_for(None, false), 2048);
        assert_eq!(preload_cap_for(None, true), 256);
        assert_eq!(preload_cap_for(Some("4096"), false), 4096);
        assert_eq!(preload_cap_for(Some(" 4096 "), false), 4096);
        assert_eq!(preload_cap_for(Some("invalid"), false), WINDOWS_PRELOAD_CAP);
        assert_eq!(preload_cap_for(Some(""), false), WINDOWS_PRELOAD_CAP);

        let total_sets = 2501usize;
        let earlier: HashMap<u64, usize> = (0..total_sets)
            .map(|rank| (0x1_0000u64 + rank as u64, rank))
            .collect();
        let recipes_by_key: HashMap<u64, Vec<u64>> = HashMap::new();

        // Default Windows cap (2048): admits ranks 0..2048 and rank-skips 2048..2501 (453 sets).
        let cap_default = preload_cap_for(None, false);
        let budget_default = RankedPreloadBudget::build(&earlier, &recipes_by_key, cap_default);
        let (keys_d, recipes_d, total_d) = (Mutex::new(HashSet::new()), Mutex::new(HashSet::new()), AtomicUsize::new(0));
        let mut admitted_d = 0usize;
        let mut skipped_d = 0usize;
        for rank in 0..total_sets {
            let key = 0x1_0000u64 + rank as u64;
            match decide_preload_for(
                false,
                false,
                true,
                key,
                0,
                false,
                false,
                cap_default,
                Some(&budget_default),
                &keys_d,
                &recipes_d,
                &total_d,
            ) {
                PreloadDecision::Admitted => admitted_d += 1,
                PreloadDecision::SkippedRank => skipped_d += 1,
                other => panic!("unexpected decision for rank {rank}: {other:?}"),
            }
        }
        assert_eq!(admitted_d, 2048);
        assert_eq!(skipped_d, 453);

        // UCL_PSO_PRELOAD_CAP=4096 override cleanly admits all 2501 sets on Windows.
        let cap_4096 = preload_cap_for(Some("4096"), false);
        let budget_4096 = RankedPreloadBudget::build(&earlier, &recipes_by_key, cap_4096);
        let (keys_hi, recipes_hi, total_hi) = (Mutex::new(HashSet::new()), Mutex::new(HashSet::new()), AtomicUsize::new(0));
        for rank in 0..total_sets {
            let key = 0x1_0000u64 + rank as u64;
            assert_eq!(
                decide_preload_for(
                    false,
                    false,
                    true,
                    key,
                    0,
                    false,
                    false,
                    cap_4096,
                    Some(&budget_4096),
                    &keys_hi,
                    &recipes_hi,
                    &total_hi,
                ),
                PreloadDecision::Admitted,
                "rank {rank} must be admitted under UCL_PSO_PRELOAD_CAP=4096"
            );
        }
    }

    #[test]
    fn tight_vram_evict_scales_windows_preload_cap_to_256_on_6gib_gpus_without_overriding_explicit_cap() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        assert_eq!(TIGHT_VRAM_WINDOWS_PRELOAD_CAP, 256);
        // Default OFF (`tight_vram_evict = false`): always preserves 2048 even on <= 6 GiB GPUs.
        assert_eq!(preload_cap_for_vram(None, false, false, Some(6 * GIB)), WINDOWS_PRELOAD_CAP);
        assert_eq!(preload_cap_for_vram(None, false, false, Some(5_226 * MIB)), WINDOWS_PRELOAD_CAP);

        // Opt-in ON (`tight_vram_evict = true`): scales to 256 on <= 6 GiB GPUs, keeps 2048 on > 6 GiB.
        assert_eq!(
            preload_cap_for_vram(None, false, true, Some(6 * GIB)),
            TIGHT_VRAM_WINDOWS_PRELOAD_CAP
        );
        assert_eq!(
            preload_cap_for_vram(None, false, true, Some(5_226 * MIB)),
            TIGHT_VRAM_WINDOWS_PRELOAD_CAP
        );
        assert_eq!(
            preload_cap_for_vram(None, false, true, Some(8 * GIB)),
            WINDOWS_PRELOAD_CAP
        );
        assert_eq!(
            preload_cap_for_vram(None, false, true, None),
            WINDOWS_PRELOAD_CAP
        );
        assert_eq!(
            preload_cap_for_vram(None, false, true, Some(0)),
            WINDOWS_PRELOAD_CAP
        );

        // Explicit `UCL_PSO_PRELOAD_CAP` always wins over tight-VRAM auto-scaling, and Wine stays 256.
        assert_eq!(preload_cap_for_vram(Some("1024"), false, true, Some(6 * GIB)), 1024);
        assert_eq!(preload_cap_for_vram(Some("all"), false, true, Some(6 * GIB)), usize::MAX);
        assert_eq!(preload_cap_for_vram(None, true, true, Some(6 * GIB)), WINE_PRELOAD_CAP);
    }
}

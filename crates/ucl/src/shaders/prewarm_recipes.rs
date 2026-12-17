//! Offline replayable PSO prewarm runner (`ucl prewarm-recipes <dir>`).
//!
//! Reads a recipe dump directory created with `UCL_PSO_RECIPE_DUMP=<dir|1>` (`recipes/*.rcp`,
//! `shaders/*.bin`, `events.jsonl`), ranks recipes unfinished-first and giant-first (LPT), and
//! replays them offline through the exact live translation + driver-cache persistence paths on
//! `1..=2` workers gated by live physical RAM and commit headroom.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::gpu::recomp;
use crate::hle::d3d12x::pso_recipes::{
    self, LoadedRecipe, Recipe, RecipeEvent, RecipeKind, VariantKind,
};
use crate::hle::d3d12x::real::{driver_cache, PreparedDevice};

const GIANT_DXIL_BYTES: usize = 256 << 10;
const GIANT_GUEST_BYTES: usize = 256 << 10;
const DEFAULT_MIN_FREE_MB: u64 = 4096;
const DEFAULT_RECYCLE_AFTER: usize = 128;

pub(super) const HELP: &str = "\
Usage: ucl prewarm-recipes <recipe dir> [options]\n\
Replays captured PSO recipes (from UCL_PSO_RECIPE_DUMP) offline into the driver-blob cache.\n\
  --workers N          concurrent replay workers (1..=2, default 1)\n\
  --min-free-mb N      minimum free physical RAM and commit MiB for 2nd worker (default 4096)\n\
  --windows N          memory window count matching the target run (default from UCL_UMA_WINDOWS)\n\
  --adapter SPEC       D3D12 adapter selector (default auto)\n\
  --only KIND          filter recipes: compute | graphics | stream | all (default all)\n\
  --unfinished-only    only replay recipes whose recorded starts exceed finishes\n\
  --max-seconds N      stop starting new recipes after N seconds\n\
  --limit N            maximum recipes to replay after ranking and filtering\n\
  --recycle-after N    recycle the D3D12 device every N recipes (default 128; 0 disables)\n\
  --max-ram-mb N       recycle the D3D12 device when process private commit exceeds N MiB (0 disables)\n\
  --no-verify          skip end-of-run driver_cache::verify_written_blobs() check\n\
  --dry-run            parse, rank, and print the replay plan without compiling\n\
  --help, -h           show this help\n";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OnlyKind {
    All,
    Compute,
    Graphics,
    Stream,
}

impl OnlyKind {
    fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "compute" | "cs" => Ok(Self::Compute),
            "graphics" | "gfx" | "legacy" => Ok(Self::Graphics),
            "stream" => Ok(Self::Stream),
            other => Err(format!(
                "invalid value for --only: {other} (expected compute, graphics, stream, or all)"
            )),
        }
    }

    fn matches(self, kind: RecipeKind) -> bool {
        match self {
            Self::All => true,
            Self::Compute => kind == RecipeKind::Compute,
            Self::Graphics => kind == RecipeKind::LegacyGraphics,
            Self::Stream => kind == RecipeKind::Stream,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Options {
    pub(super) workers: usize,
    pub(super) min_free_mb: u64,
    pub(super) windows: Option<u32>,
    pub(super) adapter: String,
    pub(super) only: OnlyKind,
    pub(super) unfinished_only: bool,
    pub(super) max_seconds: Option<u64>,
    pub(super) limit: Option<usize>,
    pub(super) no_verify: bool,
    pub(super) dry_run: bool,
    pub(super) recycle_after: usize,
    pub(super) max_ram_mb: u64,
    pub(super) help: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            workers: 1,
            min_free_mb: DEFAULT_MIN_FREE_MB,
            windows: None,
            adapter: "auto".to_string(),
            only: OnlyKind::All,
            unfinished_only: false,
            max_seconds: None,
            limit: None,
            no_verify: false,
            dry_run: false,
            recycle_after: DEFAULT_RECYCLE_AFTER,
            max_ram_mb: 0,
            help: false,
        }
    }
}

pub(super) fn parse_options(args: &[String]) -> Result<Options, String> {
    let mut opts = Options::default();
    let mut p = crate::cli::Parser::new(args);
    while let Some(arg) = p.next_arg() {
        match arg {
            "--help" | "-h" => opts.help = true,
            "--workers" => {
                let n = p.parse_usize("--workers")?;
                if n == 0 {
                    return Err("--workers must be 1 or 2".into());
                }
                opts.workers = n.min(2);
            }
            "--min-free-mb" => {
                opts.min_free_mb = p.parse_u64("--min-free-mb")?;
            }
            "--windows" => {
                let n = p.parse_usize("--windows")?;
                let w = u32::try_from(n).map_err(|_| format!("invalid value for --windows: {n}"))?;
                opts.windows = Some(w);
            }
            "--adapter" => {
                opts.adapter = p.value("--adapter")?.to_string();
            }
            "--only" => {
                opts.only = OnlyKind::parse(p.value("--only")?)?;
            }
            "--unfinished-only" => opts.unfinished_only = true,
            "--max-seconds" => {
                opts.max_seconds = Some(p.parse_u64("--max-seconds")?);
            }
            "--limit" => {
                opts.limit = Some(p.parse_usize("--limit")?);
            }
            "--no-verify" => opts.no_verify = true,
            "--dry-run" => opts.dry_run = true,
            "--recycle-after" => {
                opts.recycle_after = p.parse_usize("--recycle-after")?;
            }
            "--max-ram-mb" => {
                opts.max_ram_mb = p.parse_u64("--max-ram-mb")?;
            }
            other => return Err(crate::cli::Parser::unexpected(other)),
        }
    }
    Ok(opts)
}

#[derive(Default, Clone, Debug)]
struct EventStats {
    starts: u64,
    finishes: u64,
    cold_starts: u64,
    failed_finishes: u64,
    max_driver_ms: u64,
    max_dxil_bytes: usize,
    event_guest_bytes: usize,
    prewarm_indirect_whole: bool,
    prewarm_remap_fallback: bool,
    prewarm_quad_mask: bool,
}

#[derive(Clone, Debug)]
pub(super) struct PlannedRecipe {
    pub(super) id: u64,
    pub(super) recipe: Recipe,
    pub(super) unfinished: bool,
    pub(super) max_driver_ms: u64,
    pub(super) max_dxil_bytes: usize,
    pub(super) guest_bytes: usize,
    pub(super) cold_starts: u64,
    pub(super) failed_finishes: u64,
    pub(super) prewarm_indirect_whole: bool,
    pub(super) prewarm_remap_fallback: bool,
    pub(super) prewarm_quad_mask: bool,
    pub(super) is_giant: bool,
}

pub(super) fn plan_recipes(
    loaded: Vec<LoadedRecipe>,
    events: &[RecipeEvent],
    only: OnlyKind,
    unfinished_only: bool,
    limit: Option<usize>,
) -> Vec<PlannedRecipe> {
    let mut stats_by_id: HashMap<u64, EventStats> = HashMap::new();
    for ev in events {
        match *ev {
            RecipeEvent::Start {
                id,
                dxil_bytes,
                guest_bytes,
                cached,
            } => {
                let s = stats_by_id.entry(id).or_default();
                s.starts = s.starts.saturating_add(1);
                if !cached {
                    s.cold_starts = s.cold_starts.saturating_add(1);
                }
                s.max_dxil_bytes = s.max_dxil_bytes.max(dxil_bytes);
                s.event_guest_bytes = s.event_guest_bytes.max(guest_bytes);
            }
            RecipeEvent::Finish {
                id,
                dxil_bytes,
                driver_ms,
                cached,
                ok,
            } => {
                let s = stats_by_id.entry(id).or_default();
                s.finishes = s.finishes.saturating_add(1);
                s.max_dxil_bytes = s.max_dxil_bytes.max(dxil_bytes);
                if !cached || s.max_driver_ms == 0 {
                    s.max_driver_ms = s.max_driver_ms.max(driver_ms);
                }
                if ok == Some(false) {
                    s.failed_finishes = s.failed_finishes.saturating_add(1);
                }
            }
            RecipeEvent::Variant { id, variant } => {
                let s = stats_by_id.entry(id).or_default();
                match variant {
                    VariantKind::IndirectWhole => s.prewarm_indirect_whole = true,
                    VariantKind::RemapFallback => s.prewarm_remap_fallback = true,
                    VariantKind::QuadSampleMask => s.prewarm_quad_mask = true,
                }
            }
        }
    }

    let mut planned: Vec<PlannedRecipe> = loaded
        .into_iter()
        .filter(|r| only.matches(r.recipe.kind()))
        .filter_map(|r| {
            let s = stats_by_id.remove(&r.id).unwrap_or_default();
            let unfinished = s.starts > s.finishes;
            if unfinished_only && !unfinished {
                return None;
            }
            let guest_bytes = r.guest_bytes.max(s.event_guest_bytes);
            let is_giant = unfinished
                || s.max_dxil_bytes >= GIANT_DXIL_BYTES
                || guest_bytes >= GIANT_GUEST_BYTES;
            Some(PlannedRecipe {
                id: r.id,
                recipe: r.recipe,
                unfinished,
                max_driver_ms: s.max_driver_ms,
                max_dxil_bytes: s.max_dxil_bytes,
                guest_bytes,
                cold_starts: s.cold_starts,
                failed_finishes: s.failed_finishes,
                prewarm_indirect_whole: s.prewarm_indirect_whole,
                prewarm_remap_fallback: s.prewarm_remap_fallback,
                prewarm_quad_mask: s.prewarm_quad_mask,
                is_giant,
            })
        })
        .collect();

    // Deterministic giant-first LPT order:
    // (unfinished desc, max_driver_ms desc, max_dxil_bytes desc, guest_bytes desc, id asc).
    planned.sort_by_key(|item| {
        (
            Reverse(item.unfinished),
            Reverse(item.max_driver_ms),
            Reverse(item.max_dxil_bytes),
            Reverse(item.guest_bytes),
            item.id,
        )
    });

    if let Some(lim) = limit {
        planned.truncate(lim);
    }
    planned
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MemSnapshot {
    pub(super) avail_phys: u64,
    pub(super) free_commit: u64,
}

fn system_memory_snapshot() -> Option<MemSnapshot> {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetPerformanceInfo, PERFORMANCE_INFORMATION,
    };
    unsafe {
        let mut p: PERFORMANCE_INFORMATION = std::mem::zeroed();
        p.cb = std::mem::size_of_val(&p) as u32;
        if K32GetPerformanceInfo(&mut p, p.cb) == 0 {
            return None;
        }
        let page = p.PageSize as u64;
        let commit_total = (p.CommitTotal as u64).saturating_mul(page);
        let commit_limit = (p.CommitLimit as u64).saturating_mul(page);
        let avail_phys = (p.PhysicalAvailable as u64).saturating_mul(page);
        Some(MemSnapshot {
            avail_phys,
            free_commit: commit_limit.saturating_sub(commit_total),
        })
    }
}

fn process_private_bytes() -> Option<u64> {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        c.cb = std::mem::size_of_val(&c) as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c as *mut _ as *mut _, c.cb) == 0 {
            return None;
        }
        Some(c.PrivateUsage as u64)
    }
}

/// Dynamic physical-RAM + commit headroom admission gate for `1..=2` offline replay workers:
/// - Always admits worker #1 (`active_workers == 0`) to guarantee forward progress.
/// - Withholds worker #2 whenever `avail_phys < min_free_bytes` or `free_commit < min_free_bytes`
///   (or when memory counters cannot be read).
/// - Prevents 2 concurrent giants (`active_giants > 0 && next_is_giant`) unless both
///   `avail_phys >= 2 * min_free_bytes` and `free_commit >= 2 * min_free_bytes`.
pub(super) fn should_admit_worker(
    active_workers: usize,
    active_giants: usize,
    max_workers: usize,
    next_is_giant: bool,
    min_free_bytes: u64,
    mem: Option<MemSnapshot>,
) -> bool {
    let cap = max_workers.clamp(1, 2);
    if active_workers >= cap {
        return false;
    }
    if active_workers == 0 {
        return true;
    }
    let Some(mem) = mem else {
        return false;
    };
    let need = if active_giants > 0 && next_is_giant {
        min_free_bytes.saturating_mul(2)
    } else {
        min_free_bytes
    };
    mem.avail_phys >= need && mem.free_commit >= need
}

fn replay_one(dir: &Path, dev_raw: usize, item: &PlannedRecipe) -> Result<(), String> {
    let mut blobs: HashMap<u64, Vec<u8>> = HashMap::new();
    for key in item.recipe.shader_keys() {
        let data = pso_recipes::load_shader_blob(dir, key)?;
        blobs.insert(key, data);
    }
    match &item.recipe {
        Recipe::Compute {
            cs_key,
            flags,
            node_mask,
        } => {
            let cs = blobs
                .get(cs_key)
                .ok_or_else(|| format!("missing compute shader {cs_key:016x}"))?;
            unsafe {
                PreparedDevice::prepare_compute(
                    dev_raw,
                    cs,
                    *flags,
                    *node_mask,
                    item.prewarm_indirect_whole,
                    item.prewarm_remap_fallback,
                )
            }
        }
        Recipe::LegacyGraphics {
            raw_desc,
            inputs,
            stream_output,
            stage_keys,
        } => {
            let stages: [Option<&[u8]>; 5] = std::array::from_fn(|i| {
                stage_keys[i].and_then(|k| blobs.get(&k).map(Vec::as_slice))
            });
            unsafe {
                PreparedDevice::prepare_legacy_graphics(
                    dev_raw,
                    raw_desc,
                    inputs,
                    stream_output.as_ref(),
                    stages,
                    item.prewarm_quad_mask,
                )
            }
        }
        Recipe::Stream { subobjects } => {
            let lookup = |key: u64| blobs.get(&key).map(Vec::as_slice);
            unsafe {
                PreparedDevice::prepare_stream(
                    dev_raw,
                    subobjects,
                    &lookup,
                    item.prewarm_indirect_whole,
                    item.prewarm_remap_fallback,
                    item.prewarm_quad_mask,
                )
            }
        }
    }
}

struct BatchState {
    next_idx: usize,
    active_workers: usize,
    active_giants: usize,
    completed_in_batch: usize,
    need_recycle: bool,
}

/// Compute the CLI exit code for `ucl prewarm-recipes`:
/// - `1`: hard failure (any replay error `errs > 0` or failed driver-blob verification `!verify_ok`)
/// - `3`: incomplete run (time-capped with `remaining > 0` uncompiled recipes and zero hard failures)
/// - `0`: complete clean run (`errs == 0`, `verify_ok`, and no time-capped remainder)
pub(super) fn prewarm_exit_code(
    errs: usize,
    verify_ok: bool,
    time_capped: bool,
    remaining: usize,
) -> i32 {
    if !verify_ok || errs > 0 {
        1
    } else if time_capped && remaining > 0 {
        3
    } else {
        0
    }
}

pub(super) fn run(dir: &Path, args: &[String]) -> i32 {
    if matches!(dir.to_str(), Some("--help" | "-h")) {
        print!("{HELP}");
        return 0;
    }
    let opts = match parse_options(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("ucl prewarm-recipes: {e}");
            return 2;
        }
    };
    if opts.help {
        print!("{HELP}");
        return 0;
    }

    let windows = opts
        .windows
        .unwrap_or_else(|| crate::gpu::uma::configured_runtime_windows() as u32);
    let heap = windows > 1 && recomp::pso::heap_windows();
    if !recomp::valid_window_count(windows as usize, heap) {
        eprintln!(
            "ucl prewarm-recipes: --windows {windows}: 1 to 4, or 8 or 16 with UCL_HEAP_WINDOWS=1"
        );
        return 2;
    }

    let (loaded, events) = match pso_recipes::load_recipes_dir(dir) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("ucl prewarm-recipes: {e}");
            return 2;
        }
    };
    let total_loaded = loaded.len();
    let plan = plan_recipes(loaded, &events, opts.only, opts.unfinished_only, opts.limit);
    let unfinished_count = plan.iter().filter(|p| p.unfinished).count();
    let giant_count = plan.iter().filter(|p| p.is_giant).count();
    let variant_count = plan
        .iter()
        .filter(|p| {
            p.prewarm_indirect_whole || p.prewarm_remap_fallback || p.prewarm_quad_mask
        })
        .count();

    println!(
        "ucl prewarm-recipes: {} -> {} selected (of {} loaded; {} unfinished, {} giant, {} with variants; workers={}, min_free={} MiB, windows={})",
        dir.display(),
        plan.len(),
        total_loaded,
        unfinished_count,
        giant_count,
        variant_count,
        opts.workers,
        opts.min_free_mb,
        windows,
    );

    if opts.dry_run {
        for (i, item) in plan.iter().take(20).enumerate() {
            println!(
                "  #{:<3} {:016x} {:<15} unfinished={} driver_ms={} dxil={}B guest={}B cold={} fails={} variants=[iw={} rf={} qm={}]",
                i + 1,
                item.id,
                item.recipe.kind().as_str(),
                item.unfinished,
                item.max_driver_ms,
                item.max_dxil_bytes,
                item.guest_bytes,
                item.cold_starts,
                item.failed_finishes,
                item.prewarm_indirect_whole,
                item.prewarm_remap_fallback,
                item.prewarm_quad_mask,
            );
        }
        if plan.len() > 20 {
            println!("  ... ({} more recipes)", plan.len() - 20);
        }
        return 0;
    }

    if plan.is_empty() {
        return 0;
    }

    // Force safe offline preparation settings before creating the D3D12 device or querying caches.
    std::env::set_var("UCL_ASYNC_PSO", "0");
    std::env::set_var("UCL_PIPELINE_MAX_KB", "0");
    std::env::set_var("UCL_PSO_DISK_CACHE_SYNC", "1");
    crate::gpu::uma::leave_out();
    recomp::pso::set_title_windows(recomp::pso::windows_for(windows));

    let started = Instant::now();
    let deadline = opts
        .max_seconds
        .filter(|&s| s > 0)
        .map(|s| started + Duration::from_secs(s));
    let min_free_bytes = opts.min_free_mb.saturating_mul(1 << 20);
    let max_ram_bytes = opts.max_ram_mb.saturating_mul(1 << 20);

    let ok_count = AtomicUsize::new(0);
    let err_count = AtomicUsize::new(0);
    let recycled_count = AtomicUsize::new(0);
    let stopped_by_time = AtomicBool::new(false);
    let mut cursor = 0usize;

    while cursor < plan.len() {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            stopped_by_time.store(true, Ordering::Relaxed);
            break;
        }
        let (dev, _vendor) = match super::open_preparation_device(&opts.adapter) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("ucl prewarm-recipes: failed to open D3D12 device: {e}");
                return 2;
            }
        };
        let prepared = PreparedDevice::new(dev);
        let dev_raw = prepared.raw();

        let state = Mutex::new(BatchState {
            next_idx: cursor,
            active_workers: 0,
            active_giants: 0,
            completed_in_batch: 0,
            need_recycle: false,
        });
        let cv = Condvar::new();

        std::thread::scope(|scope| {
            for k in 0..opts.workers {
                super::worker_thread(format!("ucl-prewarm-{k}"))
                    .spawn_scoped(scope, || loop {
                        let claimed = {
                            let mut g = state.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if deadline.is_some_and(|dl| Instant::now() >= dl) {
                                    stopped_by_time.store(true, Ordering::Relaxed);
                                    break None;
                                }
                                if g.need_recycle || g.next_idx >= plan.len() {
                                    break None;
                                }
                                if g.completed_in_batch > 0
                                    && ((opts.recycle_after > 0
                                        && g.completed_in_batch >= opts.recycle_after)
                                        || (max_ram_bytes > 0
                                            && process_private_bytes()
                                                .is_some_and(|b| b >= max_ram_bytes)))
                                {
                                    g.need_recycle = true;
                                    cv.notify_all();
                                    break None;
                                }
                                let next_item = &plan[g.next_idx];
                                if should_admit_worker(
                                    g.active_workers,
                                    g.active_giants,
                                    opts.workers,
                                    next_item.is_giant,
                                    min_free_bytes,
                                    system_memory_snapshot(),
                                ) {
                                    let idx = g.next_idx;
                                    g.next_idx += 1;
                                    g.active_workers += 1;
                                    if next_item.is_giant {
                                        g.active_giants += 1;
                                    }
                                    break Some(idx);
                                }
                                g = cv
                                    .wait_timeout(g, Duration::from_millis(200))
                                    .unwrap_or_else(|e| e.into_inner())
                                    .0;
                            }
                        };
                        let Some(idx) = claimed else { break };
                        let item = &plan[idx];
                        let t0 = Instant::now();
                        let res = replay_one(dir, dev_raw, item);
                        let ms = t0.elapsed().as_millis();
                        match res {
                            Ok(()) => {
                                let done = ok_count.fetch_add(1, Ordering::Relaxed) + 1;
                                if item.is_giant || ms >= 1000 || done <= 5 || done % 25 == 0 {
                                    println!(
                                        "  [{done}/{}] ok {:016x} ({}, {} ms)",
                                        plan.len(),
                                        item.id,
                                        item.recipe.kind().as_str(),
                                        ms
                                    );
                                }
                            }
                            Err(e) => {
                                let errs = err_count.fetch_add(1, Ordering::Relaxed) + 1;
                                eprintln!(
                                    "  [err #{errs}] {:016x} ({}, {} ms): {e}",
                                    item.id,
                                    item.recipe.kind().as_str(),
                                    ms
                                );
                            }
                        }
                        let mut g = state.lock().unwrap_or_else(|e| e.into_inner());
                        g.active_workers -= 1;
                        if item.is_giant {
                            g.active_giants -= 1;
                        }
                        g.completed_in_batch += 1;
                        if (opts.recycle_after > 0 && g.completed_in_batch >= opts.recycle_after)
                            || (max_ram_bytes > 0
                                && process_private_bytes().is_some_and(|b| b >= max_ram_bytes))
                        {
                            g.need_recycle = true;
                        }
                        cv.notify_all();
                    })
                    .expect("spawn prewarm worker thread");
            }
        });

        let final_state = state.into_inner().unwrap_or_else(|e| e.into_inner());
        cursor = final_state.next_idx;
        drop(prepared);
        if final_state.need_recycle && cursor < plan.len() {
            recycled_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    let ok = ok_count.load(Ordering::Relaxed);
    let errs = err_count.load(Ordering::Relaxed);
    let recycles = recycled_count.load(Ordering::Relaxed);
    let remaining = plan.len().saturating_sub(cursor);
    let time_capped = stopped_by_time.load(Ordering::Relaxed);
    println!(
        "ucl prewarm-recipes: done in {:.1}s (ok={ok}, err={errs}, remaining={remaining}, recycles={recycles}, time_capped={time_capped})",
        started.elapsed().as_secs_f64(),
    );

    let mut verify_ok = true;
    if !opts.no_verify {
        let report = driver_cache::verify_written_blobs();
        println!(
            "  verify: expected={} written={} blobs_ok={} failed_stores={} bad={} leftover_tmp={}",
            report.expected,
            report.written,
            report.blobs_ok,
            report.failed_stores,
            report.bad,
            report.tmp,
        );
        if report.failed_stores != 0
            || report.bad != 0
            || report.tmp != 0
            || report.blobs_ok != report.written
            || !report.is_clean()
        {
            eprintln!(
                "ucl prewarm-recipes: driver cache verification failed (expected={}, written={}, blobs_ok={}, failed_stores={}, bad={}, tmp={})",
                report.expected,
                report.written,
                report.blobs_ok,
                report.failed_stores,
                report.bad,
                report.tmp,
            );
            verify_ok = false;
        }
    }

    if errs > 0 {
        eprintln!(
            "ucl prewarm-recipes: FAILED ({errs} recipe replay error(s), ok={ok}, remaining={remaining})"
        );
    }
    if time_capped && remaining > 0 {
        eprintln!(
            "ucl prewarm-recipes: INCOMPLETE (time-capped with {remaining} remaining)"
        );
    }

    prewarm_exit_code(errs, verify_ok, time_capped, remaining)
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-core-host")]
    use super::*;
    use crate::hle::d3d12x::pso_recipes::StreamSubobjectRecipe;

    fn loaded_compute(id: u64, guest_bytes: usize) -> LoadedRecipe {
        LoadedRecipe {
            id,
            recipe: Recipe::Compute {
                cs_key: id,
                flags: 0,
                node_mask: 0,
            },
            guest_bytes,
        }
    }

    fn loaded_legacy(id: u64, guest_bytes: usize) -> LoadedRecipe {
        LoadedRecipe {
            id,
            recipe: Recipe::LegacyGraphics {
                raw_desc: [0u8; pso_recipes::GFX_DESC_SIZE],
                inputs: Vec::new(),
                stream_output: None,
                stage_keys: [Some(id), None, None, None, None],
            },
            guest_bytes,
        }
    }

    fn loaded_stream(id: u64, guest_bytes: usize) -> LoadedRecipe {
        LoadedRecipe {
            id,
            recipe: Recipe::Stream {
                subobjects: vec![StreamSubobjectRecipe::Shader {
                    ty: 1,
                    shader_key: Some(id),
                }],
            },
            guest_bytes,
        }
    }

    #[test]
    fn plan_recipes_ranks_unfinished_and_giants_first_and_merges_variants() {
        let loaded = vec![
            loaded_compute(0x0010, 4096),   // finished fast small
            loaded_compute(0x0020, 8192),   // finished slow medium
            loaded_legacy(0x0030, 16384),   // unfinished (1 start, 0 finish) + quad_mask
            loaded_stream(0x0040, 300_000), // unfinished larger dxil
            loaded_compute(0x0050, 4096),   // finished equal metrics to 0x0010, higher id
        ];
        let events = vec![
            RecipeEvent::Start {
                id: 0x0010,
                dxil_bytes: 1000,
                guest_bytes: 4096,
                cached: false,
            },
            RecipeEvent::Finish {
                id: 0x0010,
                dxil_bytes: 1000,
                driver_ms: 50,
                cached: false,
                ok: Some(true),
            },
            RecipeEvent::Start {
                id: 0x0050,
                dxil_bytes: 1000,
                guest_bytes: 4096,
                cached: false,
            },
            RecipeEvent::Finish {
                id: 0x0050,
                dxil_bytes: 1000,
                driver_ms: 50,
                cached: false,
                ok: Some(true),
            },
            RecipeEvent::Start {
                id: 0x0020,
                dxil_bytes: 500_000,
                guest_bytes: 8192,
                cached: false,
            },
            RecipeEvent::Finish {
                id: 0x0020,
                dxil_bytes: 500_000,
                driver_ms: 12_000,
                cached: false,
                ok: Some(true),
            },
            RecipeEvent::Variant {
                id: 0x0020,
                variant: VariantKind::IndirectWhole,
            },
            RecipeEvent::Variant {
                id: 0x0020,
                variant: VariantKind::RemapFallback,
            },
            RecipeEvent::Start {
                id: 0x0030,
                dxil_bytes: 120_000,
                guest_bytes: 16384,
                cached: false,
            },
            RecipeEvent::Variant {
                id: 0x0030,
                variant: VariantKind::QuadSampleMask,
            },
            RecipeEvent::Start {
                id: 0x0040,
                dxil_bytes: 900_000,
                guest_bytes: 300_000,
                cached: false,
            },
        ];

        let plan = plan_recipes(loaded.clone(), &events, OnlyKind::All, false, None);
        let ids: Vec<u64> = plan.iter().map(|p| p.id).collect();
        // Unfinished first (0x40 has larger dxil than 0x30), then finished by driver_ms desc
        // (0x20), then tie-break by id asc (0x10 before 0x50).
        assert_eq!(ids, vec![0x0040, 0x0030, 0x0020, 0x0010, 0x0050]);
        assert!(plan[0].unfinished && plan[0].is_giant);
        assert!(plan[1].unfinished && plan[1].prewarm_quad_mask);
        assert!(
            !plan[2].unfinished
                && plan[2].is_giant
                && plan[2].prewarm_indirect_whole
                && plan[2].prewarm_remap_fallback
        );

        // --unfinished-only filter
        let only_unfinished = plan_recipes(loaded.clone(), &events, OnlyKind::All, true, None);
        assert_eq!(
            only_unfinished.iter().map(|p| p.id).collect::<Vec<_>>(),
            vec![0x0040, 0x0030]
        );

        // --only + --limit filters
        let only_compute = plan_recipes(loaded, &events, OnlyKind::Compute, false, Some(2));
        assert_eq!(
            only_compute.iter().map(|p| p.id).collect::<Vec<_>>(),
            vec![0x0020, 0x0010]
        );
    }

    #[test]
    fn worker_ram_admission_gate_blocks_second_worker_and_concurrent_giants_safely() {
        const MIB: u64 = 1 << 20;
        let min_free = 4096 * MIB;

        // First worker is always admitted (even with low or unknown memory) to guarantee progress.
        assert!(should_admit_worker(0, 0, 2, true, min_free, None));
        assert!(should_admit_worker(
            0,
            0,
            2,
            true,
            min_free,
            Some(MemSnapshot {
                avail_phys: 256 * MIB,
                free_commit: 256 * MIB,
            })
        ));

        // Max workers = 1 never admits a 2nd worker.
        assert!(!should_admit_worker(
            1,
            0,
            1,
            false,
            min_free,
            Some(MemSnapshot {
                avail_phys: 32_768 * MIB,
                free_commit: 32_768 * MIB,
            })
        ));

        // 2nd worker blocked when unknown memory or below min_free_mb phys/commit.
        assert!(!should_admit_worker(1, 0, 2, false, min_free, None));
        assert!(!should_admit_worker(
            1,
            0,
            2,
            false,
            min_free,
            Some(MemSnapshot {
                avail_phys: 4095 * MIB,
                free_commit: 16_384 * MIB,
            })
        ));
        assert!(!should_admit_worker(
            1,
            0,
            2,
            false,
            min_free,
            Some(MemSnapshot {
                avail_phys: 8192 * MIB,
                free_commit: 4095 * MIB,
            })
        ));

        // 2nd non-giant worker admitted at >= min_free_mb phys and commit.
        assert!(should_admit_worker(
            1,
            1,
            2,
            false,
            min_free,
            Some(MemSnapshot {
                avail_phys: 4096 * MIB,
                free_commit: 4096 * MIB,
            })
        ));

        // 2nd concurrent giant blocked below 2 * min_free_mb, admitted at >= 2 * min_free_mb.
        assert!(!should_admit_worker(
            1,
            1,
            2,
            true,
            min_free,
            Some(MemSnapshot {
                avail_phys: 8191 * MIB,
                free_commit: 16_384 * MIB,
            })
        ));
        assert!(!should_admit_worker(
            1,
            1,
            2,
            true,
            min_free,
            Some(MemSnapshot {
                avail_phys: 16_384 * MIB,
                free_commit: 8191 * MIB,
            })
        ));
        assert!(should_admit_worker(
            1,
            1,
            2,
            true,
            min_free,
            Some(MemSnapshot {
                avail_phys: 8192 * MIB,
                free_commit: 8192 * MIB,
            })
        ));
    }

    #[test]
    fn parse_prewarm_recipe_cli_options_validates_flags_and_clamps_workers() {
        let args: Vec<String> = [
            "--workers",
            "8",
            "--min-free-mb",
            "6144",
            "--windows",
            "4",
            "--adapter",
            "nvidia",
            "--only",
            "stream",
            "--unfinished-only",
            "--max-seconds",
            "1800",
            "--limit",
            "50",
            "--recycle-after",
            "32",
            "--max-ram-mb",
            "10240",
            "--no-verify",
            "--dry-run",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let opts = parse_options(&args).expect("parse valid options");
        assert_eq!(opts.workers, 2, "workers must clamp to 1..=2");
        assert_eq!(opts.min_free_mb, 6144);
        assert_eq!(opts.windows, Some(4));
        assert_eq!(opts.adapter, "nvidia");
        assert_eq!(opts.only, OnlyKind::Stream);
        assert!(opts.unfinished_only);
        assert_eq!(opts.max_seconds, Some(1800));
        assert_eq!(opts.limit, Some(50));
        assert_eq!(opts.recycle_after, 32);
        assert_eq!(opts.max_ram_mb, 10240);
        assert!(opts.no_verify);
        assert!(opts.dry_run);

        assert!(parse_options(&["--workers".into(), "0".into()]).is_err());
        assert!(parse_options(&["--only".into(), "bogus".into()]).is_err());
        assert!(parse_options(&["--unknown-flag".into()]).is_err());
    }

    #[test]
    fn prewarm_exit_code_reports_errors_verification_failures_and_time_capped_incomplete() {
        // Clean complete run -> 0.
        assert_eq!(prewarm_exit_code(0, true, false, 0), 0);
        // Time-capped right as the last item finished (remaining == 0) -> 0.
        assert_eq!(prewarm_exit_code(0, true, true, 0), 0);
        // Any replay error must return non-zero (1) even when blob verification passed.
        assert_eq!(prewarm_exit_code(1, true, false, 0), 1);
        assert_eq!(prewarm_exit_code(4, true, false, 0), 1);
        // Failed blob verification must return 1 even with 0 replay errors.
        assert_eq!(prewarm_exit_code(0, false, false, 0), 1);
        assert_eq!(prewarm_exit_code(2, false, false, 0), 1);
        // Time-capped with remaining > 0 and no hard failures -> distinct non-zero exit code 3.
        assert_eq!(prewarm_exit_code(0, true, true, 1), 3);
        assert_eq!(prewarm_exit_code(0, true, true, 17), 3);
        // Hard errors (replay errors or failed verification) take precedence over time-cap status.
        assert_eq!(prewarm_exit_code(1, true, true, 5), 1);
        assert_eq!(prewarm_exit_code(0, false, true, 5), 1);
        assert_eq!(prewarm_exit_code(2, false, true, 5), 1);
    }
}

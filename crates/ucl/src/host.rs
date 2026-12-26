//! The host process: started by the launcher with the game's command line. Sets up
//! logging, the VFS, hooks and HLE, maps the title and jumps to its entry point.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::config::Boot;

pub static HOST_MODE: AtomicBool = AtomicBool::new(false);

/// The system's commit charge and its limit in bytes (RAM plus page files): what all programs'
/// memory, and all video memory, is counted against. (0, 0): not known.
pub fn system_commit() -> (u64, u64) {
    let (commit, limit, _) = system_memory_perf();
    (commit, limit)
}

/// `(commit_total, commit_limit, physical_available)` in bytes from `K32GetPerformanceInfo`.
fn system_memory_perf() -> (u64, u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetPerformanceInfo, PERFORMANCE_INFORMATION};
    unsafe {
        let mut p: PERFORMANCE_INFORMATION = std::mem::zeroed();
        p.cb = std::mem::size_of_val(&p) as u32;
        if K32GetPerformanceInfo(&mut p, p.cb) == 0 {
            return (0, 0, 0);
        }
        let page = p.PageSize as u64;
        (p.CommitTotal as u64 * page, p.CommitLimit as u64 * page, p.PhysicalAvailable as u64 * page)
    }
}

/// Format a periodic (~30 s) process-private-memory, working-set, and page-fault breakdown line
/// combining OS process counters with UCL's tracked commit owners and live PSO counts.
fn format_process_memory_breakdown(
    proc_mem: crate::hle::d3d12x::memory_report::ProcessMemoryInfo,
    prev_faults: Option<u64>,
    elapsed_ms: u64,
    avail_phys: u64,
    sys_commit: u64,
    sys_limit: u64,
    owner: &crate::hle::d3d12x::memory_report::Snapshot,
    uma_used_peak: (u64, u64),
    live_pso_count: usize,
    live_pso_dxil_bytes: u64,
    retained_reals: usize,
    unused_60_frames: usize,
    unused_600_frames: usize,
) -> String {
    let mb = |b: u64| b >> 20;
    let fault_delta = prev_faults.map_or(0, |prev| proc_mem.page_fault_count.saturating_sub(prev));
    let secs = (elapsed_ms as f64 / 1000.0).max(0.001);
    let faults_per_sec = (fault_delta as f64 / secs).round() as u64;
    let part_mb = |name: &str| -> u64 {
        owner
            .parts
            .iter()
            .find(|p| p.kind == crate::hle::d3d12x::memory_report::Kind::Commit && p.owner == name)
            .map_or(0, |p| mb(p.bytes))
    };
    let other_commit_mb = owner
        .other(crate::hle::d3d12x::memory_report::Kind::Commit)
        .map_or(0, |v| v.max(0) as u64 >> 20);
    let uma_mb = part_mb("UMA window");
    let local_mb = owner.local.map_or(0, |s| mb(s.usage));
    let non_local_other_mb = owner.non_local.map_or(0, |s| mb(s.usage).saturating_sub(uma_mb));
    format!(
        "process memory breakdown: priv {} MB, ws {} MB, page_faults +{} ({}/s), avail_phys {} MB, sys_commit {}/{} MB; commit_owners(UMA {} MB [used {} peak {}], sparse_cpu {} MB, d3d12_heaps {} MB [local {}, non_local_other {}], other {} MB); live_psos {} ({:.1} MiB DXIL), retained {} (unused_60f {}, unused_600f {}); ucl_heap_live {} MB",
        mb(proc_mem.private_bytes),
        mb(proc_mem.working_set_bytes),
        fault_delta,
        faults_per_sec,
        mb(avail_phys),
        mb(sys_commit),
        mb(sys_limit),
        uma_mb,
        mb(uma_used_peak.0),
        mb(uma_used_peak.1),
        part_mb("sparse CPU copy"),
        part_mb("D3D12 heaps"),
        local_mb,
        non_local_other_mb,
        other_commit_mb,
        live_pso_count,
        live_pso_dxil_bytes as f64 / (1024.0 * 1024.0),
        retained_reals,
        unused_60_frames,
        unused_600_frames,
        mb(crate::alloc_guard::sites::live_bytes()),
    )
}

/// Whether commit left over (`limit - commit`) is logged as low: under `LOW_COMMIT` the first
/// time, then each time it is half of what was logged last.
fn low_commit_logged(left: u64, last: u64) -> bool {
    left < LOW_COMMIT && (last == 0 || left <= last / 2)
}

/// Commit left under which the log warns: a retail title's world took the last 6 GB in seconds.
const LOW_COMMIT: u64 = 8 << 30;

/// The system is running out of commit: said in the log (once, then at each halving). When it
/// runs out, allocations fail for every program. (Measured on a retail title's world, whose
/// process held 45 GB beside 71 GB of other programs under a 147 GB limit: the process's own
/// memory counts against the commit, its 24 GB of video memory do not.)
fn warn_low_commit(commit: u64, limit: u64, private: u64, video: u64) {
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let left = limit.saturating_sub(commit);
    let last = LAST.load(Ordering::Relaxed);
    if !low_commit_logged(left, last) {
        return;
    }
    LAST.store(left.max(1), Ordering::Relaxed);
    crate::xlog_warn!(
        "memory: the system is running out of commit: {} MB left of {} MB (RAM + page file). This process holds {} MB (and {} MB of video memory, which do not count), other programs the rest. When it runs out allocations fail for every program: close other programs or give Windows a larger page file",
        left >> 20,
        limit >> 20,
        private >> 20,
        video >> 20
    );
}

/// The graphics mode for an executable without console imports (a standalone Win64 / native
/// Vulkan title): UCL's own D3D12.X paths (the default, `d3d12`, `real`) are turned off; any other
/// explicit choice is kept (`None`).
fn non_console_graphics(graphics: &str) -> Option<&'static str> {
    let d3d12x = graphics.is_empty() || graphics.eq_ignore_ascii_case("d3d12") || graphics.eq_ignore_ascii_case("real");
    d3d12x.then_some("null")
}

struct PeekLog {
    entries: Vec<(usize, usize)>,
    last: Vec<Option<Vec<Option<u64>>>>,
}

impl PeekLog {
    fn from_env_str(v: &str) -> Self {
        let entries = crate::hle::kernelx::page_log::parse_peek(v);
        let last = vec![None; entries.len()];
        Self { entries, last }
    }

    fn is_enabled(&self) -> bool {
        !self.entries.is_empty()
    }

    fn poll_lines(&mut self, base: usize) -> Vec<String> {
        let mut lines = Vec::new();
        for (idx, &(at, n)) in self.entries.iter().enumerate() {
            let words: Vec<Option<u64>> = (0..n)
                .map(|i| {
                    let p = base.checked_add(at)?.checked_add(i.checked_mul(8)?)?;
                    if crate::gpu::shader::readable(p, 8) {
                        Some(unsafe { (p as *const u64).read_unaligned() })
                    } else {
                        None
                    }
                })
                .collect();
            if self.last[idx].as_ref() != Some(&words) {
                self.last[idx] = Some(words.clone());
                let formatted = words
                    .iter()
                    .map(|w| match w {
                        Some(v) => format!("{v:x}"),
                        None => "?".into(),
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                lines.push(format!("peek (2 s) image+{at:#x}: {formatted}"));
            }
        }
        lines
    }
}

pub fn host_main(boot_path: &Path) -> i32 {
    if std::env::var("UCL_HEAP_SITES").is_ok_and(|v| v.trim() == "1") {
        crate::alloc_guard::sites::start();
    }
    let mut boot: Boot = match std::fs::read_to_string(boot_path).map_err(|e| e.to_string()).and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string())) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("ucl host: cannot read {}: {e}", boot_path.display());
            return 0x7C1_0001;
        }
    };
    crate::hle::kernelx::process::init_child(&mut boot);
    crate::log::init(
        Some(&boot.logs_dir().join("ucl.log")),
        crate::log::Level::parse(&boot.config.log_level),
        boot.config.log_to_stderr,
    );
    if !crate::hle::kernelx::process::is_child() {
        bench::start(&boot.title, &boot.logs_dir());
    }
    crate::log::log_panics();
    crate::xlog_info!("UCL {} – host for '{}'", env!("CARGO_PKG_VERSION"), boot.title);
    crate::xlog_info!("game: {} (read-only folder: {})", boot.exe_path.display(), boot.game_root.display());
    crate::xlog_info!("UCL data: {}", boot.data_dir.display());
    crate::xlog_info!(
        "console: {} (title memory {} MiB, mode {})",
        if boot.config.is_series_s() { "Xbox Series S (lockhart)" } else { "Xbox Series X (anaconda)" },
        boot.config.title_memory_mb,
        boot.config.title_memory
    );
    if std::env::var_os("UCL_STALL_TRACE_DETAIL").is_some() {
        crate::stall::enable_detail();
        crate::xlog_info!("detailed stall attribution enabled (UCL_STALL_TRACE_DETAIL)");
    } else if std::env::var_os("UCL_STALL_TRACE").is_some() {
        crate::stall::enable();
        crate::xlog_info!("stall attribution enabled (UCL_STALL_TRACE)");
    }

    if std::env::var_os("UCL_UMA_MB").is_none() && boot.config.uma_mb != 0 {
        std::env::set_var("UCL_UMA_MB", boot.config.uma_mb.to_string());
    }
    if std::env::var_os("UCL_COHERENT_MB").is_none()
        && std::env::var_os("UCL_COHERENT_MIN_MB").is_none()
        && boot.config.coherent_mb != 0
    {
        std::env::set_var("UCL_COHERENT_MIN_MB", boot.config.coherent_mb.to_string());
    }
    if std::env::var_os("UCL_DIRECT_DXIL").is_none() && !boot.config.direct_dxil.is_empty() {
        std::env::set_var("UCL_DIRECT_DXIL", &boot.config.direct_dxil);
    }
    // `UCL_VKD3D_ENV=NAME:value,NAME:value`: settings of vkd3d-proton for a host that hands us only
    // our own variables (the console's test profile). Before d3d12 loads; what is set already wins.
    if let Ok(list) = std::env::var("UCL_VKD3D_ENV") {
        for (name, value) in list.split(',').filter_map(|e| e.trim().split_once(':')) {
            if name.starts_with("VKD3D_") && std::env::var_os(name).is_none() {
                std::env::set_var(name, value);
                crate::xlog_info!("vkd3d-proton: {name}={value}");
            }
        }
    }
    if std::env::var_os("VKD3D_FEATURE_LEVEL").is_none() && !boot.config.vkd3d_feature_level.trim().is_empty() {
        let fl = boot.config.vkd3d_feature_level.trim();
        std::env::set_var("VKD3D_FEATURE_LEVEL", fl);
        crate::xlog_info!("vkd3d-proton: VKD3D_FEATURE_LEVEL={fl}");
    }
    if std::env::var_os("UCL_NETWORK").is_none() && !boot.config.network {
        std::env::set_var("UCL_NETWORK", "0");
    }
    if std::env::var_os("UCL_ACTIVITY").is_none() && boot.config.activity {
        std::env::set_var("UCL_ACTIVITY", "1");
    }
    if !boot.config.env.is_empty() {
        let (applied, rejected) = crate::config::apply_config_env_entries(
            &boot.config.env,
            |k| std::env::var_os(k).is_some(),
            |k, v| std::env::set_var(k, v),
        );
        if !applied.is_empty() {
            crate::xlog_info!("config [env]: applied {} UCL_* override(s): {}", applied.len(), applied.join(", "));
        }
        if !rejected.is_empty() {
            crate::xlog_warn!(
                "config [env]: ignored {} non-UCL_* key(s): {}",
                rejected.len(),
                rejected.join(", ")
            );
        }
    }
    if boot.config.tile_telemetry && std::env::var("UCL_TILE_TELEMETRY").map_or(true, |v| v.trim() != "0") {
        crate::hle::d3d12x::memory_report::set_tile_telemetry(true);
    }
    let console_imports = crate::inspect::console_imports(&boot.exe_path);
    let has_console_imports = console_imports.as_ref().is_some_and(|imports| !imports.is_empty());
    let is_non_console_pe = console_imports.as_ref().is_some_and(|imports| imports.is_empty());
    // Xbox One ERA D3D11X titles (`d3d11_x.dll`) and early ERA D3D11 titles (`kernelx.dll` +
    // `d3d11.dll`) use pure PC D3D11 via `hle::d3d11x` — even when a binary statically references
    // optional `d3d12_x.dll`. Disable unused D3D12.X / coherent UMA / sparse VRAM tiles so
    // `VirtualAlloc(MEM_GRAPHICS)` does not exhaust gigabytes of GPU VRAM while running D3D11(X)
    // (escape hatch: `UCL_FORCE_D3D12X=1`). XSX (`d3d12_xs.dll`) and Xbox One GDK (`d3d12_x.dll`)
    // titles are never affected.
    let is_early_era_d3d11 = crate::inspect::has_era_d3d11_import(&boot.exe_path);
    if is_early_era_d3d11 {
        crate::hle::d3d11x::set_intercept_d3d11_dll(true);
        crate::hle::xg::set_xbox_one_mode(true);
        crate::hle::era_winrt::set_era_mode(true);
    }
    let is_era_d3d11x = (is_early_era_d3d11
        || console_imports
            .as_ref()
            .is_some_and(|imports| imports.iter().any(|d| d == crate::hle::D3D11X || d == "d3d11x.dll")))
        && std::env::var_os("UCL_FORCE_D3D12X").is_none();
    let kernel_worker = crate::hle::kernelx::process::is_child()
        && console_imports.as_ref().is_some_and(|imports| imports.iter().all(|d| d == crate::hle::KERNELX));
    if is_non_console_pe || is_era_d3d11x || kernel_worker {
        if let Some(graphics) = non_console_graphics(&boot.config.graphics) {
            boot.config.graphics = graphics.into();
        }
        if std::env::var_os("UCL_NO_UMA").is_none() {
            std::env::set_var("UCL_NO_UMA", "1");
        }
        // D3D11.X never consumes the coherent window. Avoid rewriting the
        // next-run sizing hint on every graphics allocation in this mode.
        if is_era_d3d11x && std::env::var_os("UCL_COHERENT_HEAPS").is_none() {
            std::env::set_var("UCL_COHERENT_HEAPS", "0");
        }
        if is_early_era_d3d11 {
            crate::xlog_info!("early Xbox One ERA d3d11.dll PE detected: routing d3d11.dll to HLE D3D11X (std ABI) and disabling unused D3D12.X/UMA");
        } else if is_era_d3d11x {
            crate::xlog_info!("Xbox One ERA D3D11X PE detected: disabling unused D3D12.X, UMA and PresentX stall watchdog");
        } else if kernel_worker {
            crate::xlog_info!("ERA package worker: disabling unused D3D12.X and UMA");
        } else {
            crate::xlog_info!("non-console Win64 PE detected: disabling unused D3D12.X, UMA and PresentX stall watchdog");
        }
    }
    crate::debug_tools::init(&boot.config);
    crate::hle::offline_network::install_getnameinfo_guard();
    crate::state::set_boot(boot.clone());
    crate::ram_budget::start();
    crate::dxcache_trim::start();
    crate::ram_telemetry::start(&boot.logs_dir());
    if !kernel_worker {
        if let Err(e) = crate::hle::d3d12x::present::preparation::before_guest(&boot) {
            crate::xlog_error!("Shader preparation: {e}");
            eprintln!("ucl: {e}");
            return 2;
        }
    }
    let _ = std::thread::Builder::new().name("ucl-split-counts".into()).spawn(|| loop {
        std::thread::sleep(std::time::Duration::from_secs(10));
        crate::hle::d3d12x::real::log_dispatch_chain_counts();
        crate::hle::d3d12x::title_textures::log_fence_wait_telemetry_periodic();
    });
    // Activity diagnostics and pressure policy share one bounded two-second sampler. Pressure-only
    // mode queries only adapter-local usage; it does not enable the activity hot-path probes.
    let activity = crate::hle::d3d12x::memory_report::enabled();
    let pressure = crate::hle::d3d12x::pso_async::pressure_sampling_enabled();
    let local_budget = crate::hle::d3d12x::vram::local_budget_enabled();
    let view_at = crate::hle::d3d12x::real::view_at_sampler_enabled();
    let watch_u32 = crate::watch_u32::enabled();
    let hard_reclaim = crate::hle::d3d12x::hard_vram_reclaim_enabled();
    let mut peek_log_state = PeekLog::from_env_str(&std::env::var("UCL_PEEK_LOG").unwrap_or_default());
    let peek_log = peek_log_state.is_enabled();
    if peek_log {
        crate::xlog_info!(
            "UCL_PEEK_LOG: watching {} range(s) every 2 s (logged on change)",
            peek_log_state.entries.len()
        );
    }
    if activity || pressure || local_budget || view_at || watch_u32 || hard_reclaim || peek_log {
        let name = if activity {
            "ucl-activity"
        } else if pressure {
            "ucl-pso-pressure"
        } else if local_budget {
            "ucl-local-budget"
        } else if view_at {
            "ucl-view-at"
        } else if watch_u32 {
            "ucl-watch-u32"
        } else if peek_log {
            "ucl-peek-log"
        } else {
            "ucl-vram-reclaim"
        };
        let sampler = std::thread::Builder::new().name(name.into()).spawn(move || {
            let snap = || {
                let (p, e) = crate::hle::d3d12x::present::activity();
                let (d, x) = crate::hle::d3d12x::bind::activity();
                let f = crate::hle::d3d12x::frame::activity();
                let (r, b, fail) = crate::hle::dstorage::counters();
                [p, e, d, x, f[0], f[1], f[2], f[3], r, b >> 20, fail]
            };
            let mut last = activity.then(snap);
            let mut last_looks = activity.then(crate::hle::d3d12x::sparse::look_counters);
            let mut last_table_targets = crate::hle::d3d12x::bind::table_target_stats_snapshot();
            let mut last_unknown_copy_size = 0u64;
            let mut pressure_turn = 0u64;
            let pressure_started_at = std::time::Instant::now();
            let mut cost = crate::hle::api_cost::totals();
            let mut own_cost = crate::hle::api_cost::submitter_totals();
            let mut views = crate::hle::d3d12x::gpu_view_demand::totals();
            let mut tile_calls = crate::hle::d3d12x::sparse::tile_calls();
            let mut last_mem_queries = crate::hle::kernelx::MemoryQuerySnapshot::default();
            let mut activity_ticks = 0u64;
            let sampler_started_at = std::time::Instant::now();
            const OTHER_MEM_SWEEP_SECS: [u64; 5] = [60, 300, 420, 540, 640];
            let mut next_other_sweep_idx = 0usize;
            let mut last_tick = std::time::Instant::now();
            let mut last_breakdown_at = std::time::Instant::now();
            let mut last_breakdown_faults: Option<u64> = crate::hle::d3d12x::memory_report::process_memory_info()
                .map(|m| m.page_fault_count);
            loop {
                std::thread::sleep(std::time::Duration::from_secs(2));
                let window_ms = last_tick.elapsed().as_millis() as u64;
                last_tick = std::time::Instant::now();
                let owner = activity.then(crate::hle::d3d12x::memory_report::snapshot);
                let (sampled_local, sampled_non_local) = if pressure || local_budget || view_at || hard_reclaim {
                    match owner.as_ref() {
                        Some(owner) => (owner.local, owner.non_local),
                        None if local_budget || hard_reclaim => crate::hle::d3d12x::memory_report::video_segments(),
                        None => (crate::hle::d3d12x::memory_report::local_segment(), None),
                    }
                } else {
                    (None, None)
                };
                if hard_reclaim {
                    let _ = crate::hle::d3d12x::observe_vram_segments(sampled_local, sampled_non_local);
                    let _ = crate::hle::d3d12x::trim_upload_pool_under_pressure();
                    let _ = crate::hle::d3d12x::trim_readback_pool_under_pressure();
                    let _ = crate::gpu::texture::trim_uploaders_under_pressure();
                }
                if pressure {
                    pressure_turn = pressure_turn.wrapping_add(1);
                    crate::hle::d3d12x::pso_async::update_pressure_clock_secs(
                        pressure_started_at.elapsed().as_secs(),
                    );
                    let (sys_commit, sys_limit, avail_phys) = system_memory_perf();
                    let host_ram = (sys_limit != 0).then_some(
                        crate::hle::d3d12x::pso_async::HostRamSample {
                            avail_phys,
                            commit_used: sys_commit,
                            commit_limit: sys_limit,
                        },
                    );
                    if let Some(line) = crate::hle::d3d12x::pso_async::observe_pressure_turn(
                        pressure_turn, sampled_local, host_ram,
                    ) {
                        crate::xlog_info!("{line}");
                    }
                }
                if local_budget {
                    if let Some(line) = crate::hle::d3d12x::vram::local_budget_status_line(sampled_local, sampled_non_local) {
                        crate::xlog_info!("{line}");
                    }
                }
                if activity || local_budget {
                    if let Some(line) = crate::hle::d3d12x::late_seal_busy_status_line() {
                        crate::xlog_info!("{line}");
                    }
                    if let Some(line) = crate::hle::d3d12x::deferred_queue_status_line() {
                        crate::xlog_info!("{line}");
                    }
                    if let Some(line) = crate::hle::d3d12x::scratch_creates_status_line() {
                        crate::xlog_info!("{line}");
                    }
                    if let Some(line) = crate::hle::d3d12x::residency_priority_status_line() {
                        crate::xlog_info!("{line}");
                    }
                    if let Some(line) = crate::hle::d3d12x::split_scratch_status_line() {
                        crate::xlog_info!("{line}");
                    }
                    if let Some(line) = crate::hle::d3d12x::hard_vram_reclaim_status_line() {
                        crate::xlog_info!("{line}");
                    }
                    if let Some(line) = crate::hle::d3d12x::reclaim_by_cause_status_line() {
                        crate::xlog_info!("{line}");
                    }
                    if let Some(line) = crate::hle::d3d12x::reclaim_soft_steps_status_line() {
                        crate::xlog_info!("{line}");
                    }
                }
                if view_at {
                    let _ = crate::hle::d3d12x::real::sweep_view_at_now();
                    if let Some(line) = crate::hle::d3d12x::real::view_at_status_line(sampled_local) {
                        crate::xlog_info!("{line}");
                    }
                }
                if watch_u32 {
                    for line in crate::watch_u32::sample_lines() {
                        crate::xlog_info!("{line}");
                    }
                }
                if peek_log {
                    if let Some(m) = crate::modules::main_module() {
                        for line in peek_log_state.poll_lines(m.base) {
                            crate::xlog_info!("{line}");
                        }
                    }
                }
                if !activity { continue }
                let now = snap();
                let d: Vec<u64> = now.iter().zip(last.take().unwrap()).map(|(a, b)| a - b).collect();
                crate::xlog_info!(
                    "activity (2 s): {} presents, {} submits, {} draws, {} dispatches, {} frame-event waits ({} timed out), {} frame statistics ({} not flipped); DirectStorage {} requests, {} MB, {} failed",
                    d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10]
                );
                crate::hle::dstorage::log_destination_trace();
                crate::hle::dstorage::log_verify();
                crate::hle::dstorage::log_idle_state();
                crate::hle::d3d12x::log_readback_check();
                let looks = crate::hle::d3d12x::sparse::look_counters();
                crate::xlog_info!("{}", crate::hle::d3d12x::sparse::look_line(
                    crate::hle::d3d12x::sparse::look_delta(looks, last_looks.unwrap()), 2,
                ));
                last_looks = Some(looks);
                let tt = crate::hle::d3d12x::bind::table_target_stats_snapshot();
                let (dh, dm, dns, dr) = (
                    tt.0.saturating_sub(last_table_targets.0),
                    tt.1.saturating_sub(last_table_targets.1),
                    tt.2.saturating_sub(last_table_targets.2),
                    tt.3.saturating_sub(last_table_targets.3),
                );
                last_table_targets = tt;
                if dh + dm > 0 {
                    crate::xlog_info!(
                        "table targets (2 s): {dh} hits, {dm} misses ({:.2} ms scan), {dr} recorded",
                        dns as f64 / 1e6
                    );
                }
                if crate::hle::d3d12x::unbound_write_check::on() {
                    let total_unk = crate::hle::d3d12x::unbound_write_check::unknown_copy_size_skipped();
                    if total_unk > last_unknown_copy_size {
                        let delta = total_unk - last_unknown_copy_size;
                        last_unknown_copy_size = total_unk;
                        crate::xlog_info!(
                            "D3D12.X: unbound-write: copy destination size unknown, not VA-checked ({total_unk}, +{delta})"
                        );
                    }
                }
                // the time the title's threads spent in some of UCL's calls
                let spent = crate::hle::api_cost::totals();
                let calls = crate::hle::api_cost::all_threads_summary_parts(&spent, &cost);
                cost = spent;
                if !calls.is_empty() {
                    crate::xlog_info!("calls (2 s, all threads): {}", calls.join(", "));
                }
                // `UCL_LOOK_STATS=2`: those of the thread that submits, its submits and presents
                // with them: the time of its frames, added up
                let spent = crate::hle::api_cost::submitter_totals();
                if let Some(summary) = crate::hle::api_cost::submitter_summary_line(&spent, &own_cost, window_ms) {
                    crate::xlog_info!("calls of the submitting thread (2 s): {summary}");
                }
                own_cost = spent;
                // the addresses in its GPU view the title gave the GPU, by the path they took
                let asked = crate::hle::d3d12x::gpu_view_demand::totals();
                if let Some(line) = crate::hle::d3d12x::gpu_view_demand::line(&asked, &views) {
                    crate::xlog_info!("GPU view (2 s): {line}");
                }
                views = asked;
                // the sparse queue's UpdateTileMappings calls and tiles, by kind of window
                let mappings = crate::hle::d3d12x::sparse::tile_calls();
                if let Some(line) = crate::hle::d3d12x::sparse::tile_calls_line(&mappings, &tile_calls) {
                    crate::xlog_info!("tile mappings (2 s): {line}");
                }
                tile_calls = mappings;
                // where the memory is: the process's commit, video memory, and UCL's parts of it
                let owner = owner.unwrap();
                let private = owner.commit.unwrap_or(0);
                let local = owner.local.map_or(0, |s| s.usage);
                let non_local = owner.non_local.map_or(0, |s| s.usage);
                let budget = owner.local.map_or(0, |s| s.budget);
                let (arenas, arenas_made) = crate::hle::d3d12x::vram::arena_bytes();
                let (pools, pools_mapped) = crate::hle::d3d12x::sparse::pool_bytes();
                let (pages, page_pools) = crate::hle::d3d12x::vram::page_bytes();
                let mb = |b: u64| b >> 20;
                // (at the end: tools read the line's beginning; the guard script reads the budget)
                let mut budget_text = if budget != 0 { format!("; video memory budget {} MB", mb(budget)) } else { String::new() };
                // the system's commit: this process's memory counts against it with every other
                // program's (video memory does not), and where it ends allocations fail
                let (commit, commit_limit) = system_commit();
                if commit_limit != 0 {
                    budget_text += &format!("; system commit {} of {} MB", mb(commit), mb(commit_limit));
                    warn_low_commit(commit, commit_limit, private, local);
                }
                budget_text += &format!("; ucl_heap_live {} MB", mb(crate::alloc_guard::sites::live_bytes()));
                crate::xlog_info!(
                    "memory: {} MB committed by the process; video memory {} MB local, {} MB non-local; target pages {} MB (pools {} MB); arenas {} MB in use, {} MB made; sparse pools {} MB ({} MB mapped){budget_text}",
                    mb(private),
                    mb(local),
                    mb(non_local),
                    mb(pages as u64),
                    mb(page_pools as u64),
                    mb(arenas as u64),
                    mb(arenas_made as u64),
                    mb(pools as u64),
                    mb(pools_mapped as u64)
                );
                crate::xlog_info!("{}", owner.line());
                let pso = crate::hle::d3d12x::pso_async::retention_stats();
                crate::xlog_info!(
                    "pipeline retention: {} completed background PSOs behind stand-ins; {} unused for 60+ frames, {} for 600+ frames; oldest {} frames",
                    pso.retained_reals,
                    pso.unused_60_frames,
                    pso.unused_600_frames,
                    pso.oldest_unused_frames
                );
                if (activity_ticks + 1) % 5 == 0 {
                    crate::xlog_info!("{}", crate::hle::d3d12x::real::live_native_pso_stats().line());
                    if crate::gpu::recomp::direct_mesh_wanted() {
                        if let Some(dm_line) = crate::gpu::dxil::coverage::direct_mesh_summary_line() {
                            crate::xlog_info!("{dm_line}");
                        }
                    }
                }
                let ts = crate::hle::d3d12x::vram::texel_stats();
                if ts.sampled_textures > 0 {
                    let pct = if ts.total_texels > 0 { ts.resident_texels.saturating_mul(100) / ts.total_texels } else { 0 };
                    let mtex = |n: u64| n as f64 / 1_000_000.0;
                    crate::xlog_info!(
                        "texture residency: {} sampled ({} with SRV); texels {:.1}M resident / {:.1}M srv-sampled / {:.1}M virtual ({}% resident)",
                        ts.sampled_textures,
                        ts.srv_textures,
                        mtex(ts.resident_texels),
                        mtex(ts.srv_sampled_texels),
                        mtex(ts.total_texels),
                        pct
                    );
                }
                if pages != 0 {
                    crate::xlog_info!("{}", crate::hle::d3d12x::vram::page_owners());
                }
                if let Some(lazy_line) = crate::hle::d3d12x::vram::lazy_texture_breakdown() {
                    crate::xlog_info!("{lazy_line}");
                }
                if let Some(def_line) = crate::hle::d3d12x::vram::deferred_lazy_summary() {
                    crate::xlog_info!("{def_line}");
                }
                if let Some(va_line) = crate::hle::d3d12x::vram::deferred_materialized_va_line() {
                    crate::xlog_info!("{va_line}");
                }
                if let Some(sparse_line) = crate::hle::d3d12x::sparse::tile_activity_breakdown() {
                    crate::xlog_info!("{sparse_line}");
                }
                let mem_queries = crate::hle::kernelx::memory_query_snapshot();
                if let Some(mq_line) = mem_queries.summary_line(&last_mem_queries) {
                    crate::xlog_info!("{mq_line}");
                }
                last_mem_queries = mem_queries;
                activity_ticks = activity_ticks.wrapping_add(1);
                if activity_ticks % 5 == 0 {
                    if let Some(sc_line) = crate::hle::d3d12x::vram::small_committed_gauge_line() {
                        crate::xlog_info!("{sc_line}");
                    }
                    if let Some(lh_line) = crate::hle::d3d12x::late_release_list_holds_line() {
                        crate::xlog_info!("{lh_line}");
                    }
                }
                if activity_ticks % 30 == 0 {
                    let from = std::time::Instant::now();
                    if let Some(line) = crate::hle::d3d12x::vram::deferred_memory_census() {
                        crate::xlog_info!("{line} (counted in {} ms)", from.elapsed().as_millis());
                    }
                    if let Some(coh_line) = crate::hle::d3d12x::coherent_hot_slices_status_line() {
                        crate::xlog_info!("{coh_line}");
                    }
                }
                if activity_ticks % 15 == 1 {
                    if let Some(proc_mem) = crate::hle::d3d12x::memory_report::process_memory_info() {
                        let elapsed_ms = last_breakdown_at.elapsed().as_millis() as u64;
                        last_breakdown_at = std::time::Instant::now();
                        let (sys_commit, sys_limit, avail_phys) = system_memory_perf();
                        let live_psos = crate::hle::d3d12x::real::live_native_pso_stats();
                        let uma_used_peak = crate::gpu::uma::existing()
                            .map_or((0, 0), |u| {
                                let (used, peak) = u.used_and_peak();
                                (used as u64, peak as u64)
                            });
                        let line = format_process_memory_breakdown(
                            proc_mem,
                            last_breakdown_faults,
                            elapsed_ms,
                            avail_phys,
                            sys_commit,
                            sys_limit,
                            &owner,
                            uma_used_peak,
                            live_psos.total_count(),
                            live_psos.total_dxil_bytes(),
                            pso.retained_reals,
                            pso.unused_60_frames,
                            pso.unused_600_frames,
                        );
                        last_breakdown_faults = Some(proc_mem.page_fault_count);
                        crate::xlog_info!("{line}");
                    }
                }
                if activity_ticks % 5 == 0 {
                    if let Some(hist_line) = crate::hle::d3d12x::title_textures::committed_histogram_line() {
                        crate::xlog_info!("{hist_line}");
                    }
                    if let Some(dead_line) = crate::hle::d3d12x::title_textures::dead_memory_classes_line() {
                        crate::xlog_info!("{dead_line}");
                    }
                }
                if crate::hle::d3d12x::memory_report::va_sweep::other_mem_sweep_enabled()
                    && next_other_sweep_idx < OTHER_MEM_SWEEP_SECS.len()
                    && sampler_started_at.elapsed().as_secs() >= OTHER_MEM_SWEEP_SECS[next_other_sweep_idx]
                {
                    let tag = format!("{}s", OTHER_MEM_SWEEP_SECS[next_other_sweep_idx]);
                    next_other_sweep_idx += 1;
                    let sweep = crate::hle::d3d12x::memory_report::va_sweep::capture();
                    for line in sweep.format_lines(&tag).into_iter().chain(crate::alloc_guard::sites::lines(40)) {
                        crate::xlog_info!("{line}");
                    }
                    if next_other_sweep_idx == 1 && crate::hle::d3d12x::memory_report::va_sweep::content_enabled() {
                        if let Some(line) = sweep.content_line(&tag) {
                            crate::xlog_info!("{line}");
                        }
                    }
                }
                // past the budget Windows moves the process's video memory off the card and
                // every frame pays for bringing it back; a run at the card's limit is also
                // where the driver gave up (the guard script ends a run that stays there)
                if let Some(over) = crate::hle::d3d12x::real::over_video_budget(local, budget) {
                    crate::xlog_warn!("video memory: {} MB in use, {} MB over the budget of {} MB Windows gives this process", mb(local), mb(over), mb(budget));
                }
                last = Some(now);
            }
        });
        if let Err(e) = sampler {
            crate::xlog_warn!("D3D12.X: could not start the activity/pressure sampler: {e}");
        }
    }
    // The title's memory that holds zeros and that nothing uses gives its memory back.
    crate::hle::kernelx::window_use::idle::start();
    crate::hle::kernelx::window_use::strangers::start();
    // Background zero-page memory scanner (`UCL_TRACE_ZERO_SCAN=off|window|full`, default `off`).
    // Decoupled from `UCL_ACTIVITY` so performance/diagnostic runs never pay background
    // `ReadProcessMemory` page-fault overhead unless explicitly requested.
    match zero_scan_mode() {
        ZeroScanMode::Off => {}
        mode @ (ZeroScanMode::Window | ZeroScanMode::Full) => {
            let window_only = mode == ZeroScanMode::Window;
            let scanner = std::thread::Builder::new().name("ucl-zero-scan".into()).spawn(move || {
                while crate::gpu::uma::get().is_none() {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                }
                if let Err(err) = crate::hle::kernelx::verify_zero_scan_read_process_memory() {
                    crate::xlog_warn!("zero-scan disabled: ReadProcessMemory failed ({err:#x})");
                    return;
                }
                // Run a handful of low-frequency background zero-page scans (menu, late menu,
                // streaming onset, then every 30 s) to measure committed-but-all-zero memory
                // separately for GPU-visible and CPU-only regions.
                let mut scan_num: u32 = 0;
                loop {
                    let wait_secs = match scan_num {
                        0 => 40,
                        1 => 60,
                        _ => 30,
                    };
                    std::thread::sleep(std::time::Duration::from_secs(wait_secs));
                    scan_num = scan_num.saturating_add(1);
                    // (a scan builds lists of every mapped page: not while direct memory is short)
                    if crate::hle::d3d12x::governor::short_of_memory() {
                        crate::xlog_info!(
                            "memory zero-scan (#{scan_num}) skipped: {} MB of direct memory free",
                            crate::hle::d3d12x::governor::free().unwrap_or(0)
                        );
                        continue;
                    }
                    let report = crate::hle::kernelx::scan_zero_memory_snapshot(window_only);
                    if window_only {
                        crate::xlog_info!("memory zero-scan (#{scan_num}, {} ms): only the title's memory in the coherent windows", report.elapsed_ms);
                    } else {
                        crate::xlog_info!("{}", report.format_line(scan_num));
                        crate::xlog_info!("{}", report.format_sparse_tile_line(scan_num));
                    }
                    if crate::hle::kernelx::lazy::sparse_cpu_enabled() {
                        use crate::hle::kernelx::lazy;
                        let (backing_pages, phys_pages) = lazy::sparse_counts();
                        let (first_use, ensured) = lazy::sparse_committed();
                        crate::xlog_info!(
                            "memory zero-scan (#{scan_num}) sparse lazy CPU (UCL_SPARSE_LAZY_CPU): {} MB still uncommitted (alloc/commit {} MB, phys-mapped {} MB); committed {} MB by first use, {} MB before kernel calls or UCL's writes",
                            ((backing_pages + phys_pages) * lazy::PAGE) >> 20,
                            (backing_pages * lazy::PAGE) >> 20,
                            (phys_pages * lazy::PAGE) >> 20,
                            (first_use as usize * lazy::PAGE) >> 20,
                            (ensured as usize * lazy::PAGE) >> 20
                        );
                    }
                    for line in report.format_coherent_alloc_lines(scan_num) {
                        crate::xlog_info!("{line}");
                    }
                }
            });
            if let Err(e) = scanner {
                crate::xlog_warn!("D3D12.X: could not start the zero-page memory scanner: {e}");
            }
        }
    }
    // `UCL_THREAD_DUMP_AT=s1,s2…`: where every thread is at those seconds (a stalled title), and
    // which title fences and UCL queue waits are behind then
    if let Ok(v) = std::env::var("UCL_THREAD_DUMP_AT") {
        let at: Vec<f64> = v.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        if !at.is_empty() {
            crate::hle::d3d12x::list_x::enable_sync_state_tracing();
        }
        let _ = std::thread::Builder::new().name("ucl-thread-dump".into()).spawn(move || {
            let t0 = std::time::Instant::now();
            for s in at {
                let left = s - t0.elapsed().as_secs_f64();
                if left > 0.0 {
                    std::thread::sleep(std::time::Duration::from_secs_f64(left));
                }
                crate::eh::dump_threads();
                crate::hle::d3d12x::list_x::log_sync_state(&format!("{s} s"));
            }
        });
    }
    // Automatic 0-FPS loading / rendering stall watchdog (disable with UCL_NO_STALL_WATCH=1).
    // Captures GPU/DirectStorage/VRAM counters + thread dump once per stall so black-screen
    // bug reports always contain actionable diagnostics.
    if has_console_imports && !is_era_d3d11x && !kernel_worker && std::env::var_os("UCL_NO_STALL_WATCH").is_none() {
        let _ = std::thread::Builder::new().name("ucl-stall-watch".into()).spawn(|| {
            const INITIAL_STALL_SECS: u64 = 30;
            const RUNTIME_STALL_SECS: u64 = 15;
            let ps5_root = std::path::Path::new("Z:\\data\\homebrew\\PPSA83601");
            let hud_path = ps5_root.join("hud_stats.txt");
            let req_path = ps5_root.join("dump_diag.req");
            let diag_path = ps5_root.join("diag_dump.log");
            let mut last_presents = crate::hle::d3d12x::present::activity().0;
            let mut last_fps_presents = last_presents;
            let mut last_fps_at = std::time::Instant::now();
            let mut last_progress = std::time::Instant::now();
            let mut reported_stall = false;
            let mut tick: u64 = 0;

            let format_telemetry = |phase: &str, elapsed_s: u64| -> String {
                let (presents, submits) = crate::hle::d3d12x::present::activity();
                let (draws, dispatches) = crate::hle::d3d12x::bind::activity();
                let f = crate::hle::d3d12x::frame::activity();
                let (ds_req, ds_bytes, ds_fail) = crate::hle::dstorage::counters();
                let (local, non_local, _) = crate::hle::d3d12x::real::video_memory().unwrap_or((0, 0, 0));
                let (arenas, arenas_made) = crate::hle::d3d12x::vram::arena_bytes();
                let (pools, pools_mapped) = crate::hle::d3d12x::sparse::pool_bytes();
                format!(
                    "phase={phase}, idle={elapsed_s}s, presents={presents}, submits={submits}, draws={draws}, dispatches={dispatches}, frame_waits={}/{} timeouts, DirectStorage={ds_req} req/{} MiB/{ds_fail} fail, VRAM={} MiB local/{} MiB non-local, arenas={}/{} MiB, sparse={}/{} MiB",
                    f[0],
                    f[1],
                    ds_bytes >> 20,
                    local >> 20,
                    non_local >> 20,
                    arenas >> 20,
                    arenas_made >> 20,
                    pools >> 20,
                    pools_mapped >> 20
                )
            };

            loop {
                std::thread::sleep(std::time::Duration::from_millis(500));
                tick = tick.wrapping_add(1);

                // Manual diagnostic dump triggered from the PS5 Touchpad Quick Menu
                if req_path.is_file() {
                    let _ = std::fs::remove_file(&req_path);
                    let summary = format_telemetry("manual-dump", last_progress.elapsed().as_secs());
                    crate::xlog_warn!("TOUCHPAD DIAG DUMP: {summary}");
                    crate::eh::dump_threads();
                    crate::log::flush();
                    let _ = std::fs::write(&diag_path, format!("TrinityXSX Touchpad Diagnostic Dump\n{summary}\n"));
                }

                let menu_open = crate::hle::d3d12x::present::title_menu_open();
                let (presents, _) = crate::hle::d3d12x::present::activity();

                // Update compact 1-line HUD telemetry every ~1s while game is running (not paused in menu)
                if !menu_open && tick.is_multiple_of(2) && ps5_root.is_dir() {
                    let dt = last_fps_at.elapsed().as_secs_f64();
                    if dt >= 0.9 {
                        let df = presents.saturating_sub(last_fps_presents) as f64;
                        let fps = df / dt;
                        let ms = if fps > 0.05 { 1000.0 / fps } else { 0.0 };
                        let (local, non_local, _) = crate::hle::d3d12x::real::video_memory().unwrap_or((0, 0, 0));
                        let line = if presents == 0 {
                            format!("LOADING  |  VRAM {}+{} MB  |  FRAME 0\n", local >> 20, non_local >> 20)
                        } else if fps < 0.05 {
                            format!("0.0 FPS (STALLED)  |  VRAM {}+{} MB  |  FRAME {}\n", local >> 20, non_local >> 20, presents)
                        } else {
                            format!("{fps:.1} FPS  |  {ms:.1} MS  |  VRAM {}+{} MB  |  FRAME {presents}\n", local >> 20, non_local >> 20)
                        };
                        let _ = std::fs::write(&hud_path, line);
                        last_fps_presents = presents;
                        last_fps_at = std::time::Instant::now();
                    }
                }

                if menu_open {
                    last_progress = std::time::Instant::now();
                    last_fps_presents = presents;
                    last_fps_at = std::time::Instant::now();
                    continue;
                }
                if presents != last_presents {
                    if reported_stall {
                        crate::xlog_info!("STALL: rendering resumed (presents={presents})");
                        reported_stall = false;
                    }
                    last_presents = presents;
                    last_progress = std::time::Instant::now();
                    continue;
                }
                let threshold = if presents == 0 { INITIAL_STALL_SECS } else { RUNTIME_STALL_SECS };
                if !reported_stall && last_progress.elapsed().as_secs() >= threshold {
                    reported_stall = true;
                    let phase = if presents == 0 { "initial-loading" } else { "in-game" };
                    let summary = format_telemetry(phase, last_progress.elapsed().as_secs());
                    crate::xlog_warn!("STALL: no new frame ({summary})");
                    crate::eh::dump_threads();
                    crate::log::flush();
                }
            }
        });
    }
    crate::stubs::init_db(&boot.config.stub_returns);
    crate::hle::init(&boot.config);
    crate::hle::kernelx::fine_timer();
    crate::hle::wasapi::install();
    crate::loader::set_cache_dir(boot.cache_dir());
    let patch_file = match crate::config::load_patch_file(&boot.data_dir.join("patches.toml")) {
        Ok(pf) => pf,
        Err(e) => {
            crate::xlog_error!("patches.toml: {e}");
            crate::config::PatchFile::default()
        }
    };
    let mut all_patches = boot.config.patches.clone();
    all_patches.extend(patch_file.patches);
    if !all_patches.is_empty() {
        crate::xlog_info!("patches: loaded {} configured byte patch(es)", all_patches.len());
        crate::loader::set_patches(all_patches);
    }
    let mut all_args = boot.config.args.clone();
    all_args.extend(patch_file.args);
    if !all_args.is_empty() {
        crate::xlog_info!("command line overrides: appending {} arg(s)", all_args.len());
        crate::hle::kernelx::append_command_line_args(&all_args);
    }
    let mut dirs = vec![boot.game_root.clone()];
    if let Some(p) = boot.exe_path.parent() {
        if p != boot.game_root {
            dirs.insert(0, p.to_path_buf());
        }
    }
    crate::resolver::set_search_dirs(dirs);

    let mounts: Vec<(String, String)> = boot.config.mounts.iter().map(|(k, v)| (k.clone(), boot.expand(v))).collect();
    // (the shader cache is UCL's too: on a drive a console mount names it must stay where it is)
    let mut vfs = crate::vfs::Vfs::new(&boot.game_root, &boot.data_dir, mounts).own_folder(&crate::gpu::recomp::dxc::cache_dir());
    // so is a benchmark's result: the title's write redirection must not move it into the overlay
    if let Some(dir) = bench::out_path(&boot.logs_dir()).as_deref().and_then(Path::parent) {
        vfs = vfs.own_folder(dir);
    }
    crate::vfs::init(vfs);
    let _ = std::fs::create_dir_all(boot.data_dir.join("temp"));

    if let Err(e) = crate::vfs_hooks::install() {
        crate::xlog_error!("VFS: not all hooks installed: {e}");
    }
    if let Err(e) = crate::eh::install_pc_hook() {
        crate::xlog_error!("hook RtlPcToFileHeader: {e} – C++ exceptions in the game may not work");
    }
    crate::eh::install_crash_handler();
    crate::eh::start_probes();
    crate::hle::d3d12x::backend_before_guest();
    HOST_MODE.store(true, Ordering::Release);

    // `UCL_RUN_SECONDS=n`: the title ends itself after n seconds – the GPU drained, the log and
    // report written (a process killed from outside with GPU work in flight can hang in the driver)
    if let Some(secs) = std::env::var("UCL_RUN_SECONDS").ok().and_then(|v| v.parse::<u64>().ok()) {
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(secs));
            // (before anything the title still needs is shut down)
            if let Some(_exit_owner) = crate::hle::d3d12x::pso_async::finish_for_shutdown(
                "run_seconds",
                || {
                    // Emit the pre-drain gameplay boundary BEFORE warm cutoff activates so
                    // harnesses can separate steady gameplay metrics from shutdown drain duration.
                    let (pre_shown, pre_presented) = crate::hle::d3d12x::present::counters();
                    crate::xlog_info!(
                        "D3D12.X: warm cutoff reached (t={secs} s, frames={pre_shown}, presents={pre_presented})"
                    );
                },
                || {
                    let (shown, presented) = crate::hle::d3d12x::present::counters();
                    crate::xlog_info!(
                        "UCL_RUN_SECONDS: {secs} s – ending the title ({shown} frames shown, {presented} PresentX calls)"
                    );
                    crate::hle::d3d12x::bvh_tile_demand::log_summary();
                },
            ) {
                crate::hle::d3d12x::real::end_title(0);
            }
        });
    }

    let main = match crate::loader::load_main(&boot.exe_path) {
        Ok(m) => m,
        Err(e) => {
            crate::xlog_error!("loading the game failed: {e}");
            crate::report::write_final(Some(format!("loader: {e}")));
            return 0x7C1_0002;
        }
    };
    unsafe { crate::hle::kernelx::adopt_title_hooks(&main) };
    unsafe { crate::debug_tools::install_sw_probes(main.base, &boot.config.sw_probes) };
    crate::report::write_final(None);
    let code = crate::loader::run_main(&main);
    crate::xlog_info!("game entry point returned code {code}");
    crate::report::write_final(None);
    crate::ram_telemetry::flush_final("host_exit");
    crate::gpu::recomp::pso::log_final_telemetry();
    crate::hle::d3d12x::bvh_tile_demand::log_summary();
    crate::hle::d3d12x::title_textures::log_fence_wait_telemetry();
    crate::hle::d3d12x::bind::log_slicer_va_summary(true);
    crate::log::flush();
    crate::hle::d3d12x::pso_async::shutdown_used();
    crate::hle::d3d12x::real::shutdown_indirect_split_records(std::time::Duration::from_millis(500));
    code as i32
}

/// Benchmark mode (TrinityXSX): with `UCL_BENCH_SECONDS=N`, wait for the first frame, let the
/// title run `UCL_BENCH_WARMUP` seconds (default 15), record N seconds of presented frames, write
/// a JSON summary to `UCL_BENCH_OUT` (default `<logs>/bench.json`) and end the process. The
/// library's benchmark queue and `tools/ps5_bench.py` drive it; `UCL_BENCH_ID` names the title in
/// the result (default: the title's folder name).
pub mod bench {
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    /// Longest wait for the first frame before the run counts as "no-frames".
    const FIRST_FRAME_TIMEOUT: Duration = Duration::from_secs(600);
    /// A frame that took longer than this is a visible stall.
    const STALL_MS: f64 = 100.0;

    #[derive(Debug, Default, PartialEq, serde::Serialize)]
    pub struct Summary {
        pub version: u32,
        pub identity: String,
        /// "ok", "no-frames" or "crashed"
        pub status: String,
        pub seconds: f64,
        pub frames: u64,
        pub avg_fps: f64,
        pub p50_ms: f64,
        pub p95_ms: f64,
        pub p99_ms: f64,
        pub max_ms: f64,
        /// average frame rate of the slowest 1 % of frames
        pub low1_fps: f64,
        pub stalls_100ms: u64,
        /// seconds from the start of the host to the first presented frame
        pub first_frame_s: f64,
        pub peak_commit_mb: u64,
    }

    /// Frame statistics from the times between presents (ms), measured over `seconds`.
    pub fn summarize(intervals_ms: &[f64], frames: u64, seconds: f64) -> Summary {
        let mut sorted: Vec<f64> = intervals_ms.iter().copied().filter(|v| v.is_finite()).collect();
        sorted.sort_by(f64::total_cmp);
        let pct = |p: f64| -> f64 {
            if sorted.is_empty() {
                return 0.0;
            }
            let rank = ((p * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
            sorted[rank - 1]
        };
        let worst = sorted.len().div_ceil(100);
        let low1 = if worst == 0 {
            0.0
        } else {
            let mean = sorted[sorted.len() - worst..].iter().sum::<f64>() / worst as f64;
            if mean > 0.0 { 1000.0 / mean } else { 0.0 }
        };
        let round = |v: f64| (v * 100.0).round() / 100.0;
        Summary {
            version: 1,
            status: if frames >= 2 { "ok" } else { "no-frames" }.into(),
            seconds: round(seconds),
            frames,
            avg_fps: if seconds > 0.0 { round(frames as f64 / seconds) } else { 0.0 },
            p50_ms: round(pct(0.50)),
            p95_ms: round(pct(0.95)),
            p99_ms: round(pct(0.99)),
            max_ms: round(sorted.last().copied().unwrap_or(0.0)),
            low1_fps: round(low1),
            stalls_100ms: sorted.iter().filter(|&&v| v > STALL_MS).count() as u64,
            ..Summary::default()
        }
    }

    fn intervals_ms(times: &[Instant]) -> Vec<f64> {
        times.windows(2).map(|w| w[1].duration_since(w[0]).as_secs_f64() * 1000.0).collect()
    }

    fn env_secs(name: &str) -> Option<u64> {
        std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
    }

    fn peak_commit_mb() -> u64 {
        unsafe {
            use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
            let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
            c.cb = std::mem::size_of_val(&c) as u32;
            K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut c as *mut _ as *mut _, c.cb);
            (c.PeakPagefileUsage >> 20) as u64
        }
    }

    fn write(out: &Path, summary: &Summary) {
        if let Some(parent) = out.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp = out.with_extension("json.tmp");
        let text = serde_json::to_string_pretty(summary).unwrap_or_default() + "\n";
        if std::fs::write(&tmp, text).is_ok() && std::fs::rename(&tmp, out).is_err() {
            let _ = std::fs::remove_file(out);
            let _ = std::fs::rename(&tmp, out);
        }
    }

    // A terminal failure invalidates the whole aggregate, including its FPS.
    // Leave process exit and diagnostics to the thread reporting the failure.
    fn invalidate(summary: &mut Summary) {
        *summary = Summary {
            version: summary.version,
            identity: std::mem::take(&mut summary.identity),
            status: "crashed".into(),
            ..Summary::default()
        };
    }

    // Check both sides of the file write. A failure during final telemetry
    // is checked again immediately before the normal benchmark exit.
    pub(super) fn publish_checked(
        summary: &mut Summary,
        mut faulted: impl FnMut() -> bool,
        mut save: impl FnMut(&Summary),
    ) -> bool {
        if !faulted() {
            save(summary);
            if !faulted() {
                return true;
            }
        }
        invalidate(summary);
        save(summary);
        false
    }

    fn publish(out: &Path, summary: &mut Summary) -> bool {
        let valid = publish_checked(summary, crate::eh::crash_in_progress, |s| write(out, s));
        if !valid {
            crate::xlog_warn!("bench: result invalidated by crash reporting or failed process exit");
        }
        valid
    }

    fn finish(out: &Path, summary: &mut Summary, code: i32) {
        if crate::eh::crash_in_progress() {
            invalidate(summary);
            write(out, summary);
            return;
        }
        std::process::exit(code);
    }

    fn seconds() -> Option<u64> {
        env_secs("UCL_BENCH_SECONDS").filter(|s| (1..=3600).contains(s))
    }

    /// Where the result goes when a benchmark runs (`UCL_BENCH_OUT`, else `<logs>/bench.json`).
    pub fn out_path(logs_dir: &Path) -> Option<PathBuf> {
        seconds()?;
        Some(std::env::var_os("UCL_BENCH_OUT").map(PathBuf::from).unwrap_or_else(|| logs_dir.join("bench.json")))
    }

    /// Start the benchmark thread when `UCL_BENCH_SECONDS` asks for one.
    pub fn start(title: &str, logs_dir: &Path) {
        let (Some(seconds), Some(out)) = (seconds(), out_path(logs_dir)) else { return };
        let warmup = env_secs("UCL_BENCH_WARMUP").unwrap_or(15).min(600);
        let identity = std::env::var("UCL_BENCH_ID").unwrap_or_else(|_| title.to_owned());
        crate::xlog_info!("bench: {seconds} s after the first frame and {warmup} s of warm-up -> {}", out.display());
        let started = Instant::now();
        let _ = std::thread::Builder::new().name("ucl-bench".into()).spawn(move || {
            let presents = || crate::hle::d3d12x::present::activity().0;
            while presents() == 0 {
                if started.elapsed() > FIRST_FRAME_TIMEOUT {
                    let mut summary = Summary { version: 1, identity, status: "no-frames".into(), ..Summary::default() };
                    if !publish(&out, &mut summary) {
                        return;
                    }
                    crate::xlog_warn!("bench: no frame in {} s", FIRST_FRAME_TIMEOUT.as_secs());
                    crate::ram_telemetry::flush_final("bench_no_frames");
                    crate::gpu::recomp::pso::log_final_telemetry();
                    crate::log::flush();
                    finish(&out, &mut summary, 3);
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            let first_frame_s = started.elapsed().as_secs_f64();
            std::thread::sleep(Duration::from_secs(warmup));
            crate::hle::d3d12x::present::bench_record(true);
            let measured = Instant::now();
            std::thread::sleep(Duration::from_secs(seconds));
            let times = crate::hle::d3d12x::present::bench_record(false);
            let mut summary = summarize(&intervals_ms(&times), times.len() as u64, measured.elapsed().as_secs_f64());
            summary.identity = identity;
            summary.first_frame_s = (first_frame_s * 100.0).round() / 100.0;
            summary.peak_commit_mb = peak_commit_mb();
            if !publish(&out, &mut summary) {
                return;
            }
            crate::xlog_info!(
                "bench: {} frames, {} FPS, p99 {} ms, 1% low {} FPS, {} stalls -> {}",
                summary.frames,
                summary.avg_fps,
                summary.p99_ms,
                summary.low1_fps,
                summary.stalls_100ms,
                out.display()
            );
            crate::ram_telemetry::flush_final("bench_exit");
            crate::gpu::recomp::pso::log_final_telemetry();
            crate::hle::d3d12x::bvh_tile_demand::log_summary();
            crate::log::flush();
            finish(&out, &mut summary, 0);
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ZeroScanMode {
    Off,
    Window,
    Full,
}

fn parse_zero_scan_mode(val: Option<&str>) -> ZeroScanMode {
    match val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("0") | Some("off") | Some("false") | Some("no") => ZeroScanMode::Off,
        Some("window") => ZeroScanMode::Window,
        Some("full") | Some("1") | Some("on") | Some("true") | Some("yes") => ZeroScanMode::Full,
        Some(other) => {
            crate::xlog_warn!(
                "UCL_TRACE_ZERO_SCAN={other:?} unrecognized (expected off|window|full); disabling zero-scan"
            );
            ZeroScanMode::Off
        }
    }
}

fn zero_scan_mode() -> ZeroScanMode {
    parse_zero_scan_mode(std::env::var("UCL_TRACE_ZERO_SCAN").ok().as_deref())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod bench_and_pc_exe_tests;

//! How much direct memory the PS5 has left, and a pressure level from it (`UCL_DMEM_GOVERNOR`).
//!
//! On the PS5 the title, Wine, UCL and the GPU driver share one pool of direct memory. When it
//! runs out, the next allocation anywhere ends the process. This module only watches: a thread
//! of its own reads the free memory twice a second and keeps a level (green, soft, hard,
//! critical) that later changes can act on, and logs where the memory goes.
//!
//! The signal is DXGI's video memory info. RADV on the PS5 reports the whole pool as its heaps
//! and what is free in 2 MiB pieces as their budgets less their use, split between the local
//! (2/3) and non-local (1/3) heaps: the two remainders add up to the free direct memory with no
//! floor (Wine's GlobalMemoryStatusEx stops at 1 GiB). RADV refreshes it once a second and a
//! refresh walks the whole pool, so it is never asked on a title thread.

mod page_tables;
pub(super) use page_tables::upload_level;

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::ID3D12Device;

/// How close memory is to running out (ordered: a higher level is closer).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Level {
    Green = 0,
    Soft = 1,
    Hard = 2,
    Critical = 3,
}

impl Level {
    const ALL: [Level; 4] = [Level::Green, Level::Soft, Level::Hard, Level::Critical];

    pub(super) fn name(self) -> &'static str {
        ["green", "soft", "hard", "critical"][self as usize]
    }

    fn below(self) -> Level {
        Level::ALL[(self as usize).saturating_sub(1)]
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Off,
    /// levels and log lines only
    Observe,
    On,
}

/// `UCL_DMEM_GOVERNOR`: unset → on for the PS5 adapter under Wine, off elsewhere; `0`/`off`/
/// `false` → off; `log` → observe only; anything else (`1`, `on`) → on.
fn mode_for(env: Option<&str>, ps5: bool) -> Mode {
    match env.map(str::trim) {
        None | Some("") => if ps5 { Mode::On } else { Mode::Off },
        Some("0" | "off" | "false") => Mode::Off,
        Some("log") => Mode::Observe,
        Some(_) => Mode::On,
    }
}

/// Free MB below which soft, hard and critical begin.
const THRESHOLDS: [u32; 3] = [900, 600, 300];
/// A level is left once free memory is this much above where it began…
const LEAVE_MARGIN_MB: u32 = 150;
/// …for this long; one level at a time.
const LEAVE_AFTER_MS: u64 = 1000;
/// How far ahead the falling trend is followed: RADV's figure can be a second old.
const AHEAD_S: f64 = 1.0;
/// The trend is the change over this window of samples…
const TREND_WINDOW_MS: u64 = 3000;
/// …once it spans this much. RADV's figure moves in steps a second apart, so the change from
/// one sample to the next is all or nothing: a trend over a shorter span swings between twice
/// the real rate and a quarter of it, and a single drop looks like a steep fall.
const TREND_MIN_SPAN_MS: u64 = 1500;
/// How often the thread asks (RADV refreshes once a second).
const SAMPLE_MS: u64 = 500;

/// `UCL_DMEM_GOVERNOR_MB=soft,hard,critical` (falling), else the defaults.
fn thresholds_from(env: Option<&str>) -> [u32; 3] {
    let Some(v) = env else { return THRESHOLDS };
    let parts: Vec<u32> = v.split(',').filter_map(|s| s.trim().parse().ok()).collect();
    match parts[..] {
        [s, h, c] if s > h && h > c => [s, h, c],
        _ => {
            crate::xlog_warn!("D3D12.X: UCL_DMEM_GOVERNOR_MB={v:?} is not three falling numbers of MB – using {THRESHOLDS:?}");
            THRESHOLDS
        }
    }
}

/// MB held back for UCL's first failed allocation (`alloc_guard`).
const BALLAST_MB: usize = 32;

/// `UCL_DMEM_BALLAST_MB`: MB of ballast (0: none), else `BALLAST_MB`.
fn ballast_mb_from(env: Option<&str>) -> usize {
    env.and_then(|v| v.trim().parse().ok()).unwrap_or(BALLAST_MB)
}

/// One DXGI memory segment, in bytes.
#[derive(Clone, Copy, Default, Debug)]
struct Segment {
    usage: u64,
    budget: u64,
}

/// Free MB from the local and non-local segments: their remainders added up, or the local one
/// alone when both report the same heap (`unified`: the adapter says its video memory is the
/// shared system memory; DXGI then shows the one heap in both).
fn free_mb(local: Segment, non_local: Segment, unified: bool) -> u32 {
    let rest = |s: Segment| s.budget.saturating_sub(s.usage);
    let same = unified || (local.budget == non_local.budget && local.usage == non_local.usage && local.usage > 0);
    let bytes = if same { rest(local) } else { rest(local).saturating_add(rest(non_local)) };
    u32::try_from(bytes >> 20).unwrap_or(u32::MAX)
}

/// The level, from the samples it is given.
struct Tracker {
    thresholds: [u32; 3],
    level: Level,
    /// since when free memory is far enough above the level's threshold to step down
    above_since: Option<u64>,
    /// the samples of the last `TREND_WINDOW_MS` (time, free MB)
    recent: std::collections::VecDeque<(u64, u32)>,
    /// MB a second over `recent` (negative: falling)
    slope: f64,
}

impl Tracker {
    fn new(thresholds: [u32; 3]) -> Self {
        let recent = std::collections::VecDeque::with_capacity((TREND_WINDOW_MS / 250 + 2) as usize);
        Tracker { thresholds, level: Level::Green, above_since: None, recent, slope: 0.0 }
    }

    /// Where `free` is in a second at the falling trend.
    fn projected(&self, free: u32) -> u32 {
        (free as f64 + self.slope.min(0.0) * AHEAD_S).max(0.0) as u32
    }

    fn level_for(&self, free: u32) -> Level {
        match self.thresholds.iter().rposition(|&t| free < t) {
            Some(i) => Level::ALL[i + 1],
            None => Level::Green,
        }
    }

    /// A sample of `free` MB at `now_ms`; the change of level if there is one. A level is entered
    /// as soon as free memory or where it is heading is below it, and left one level at a time,
    /// after free memory has stayed `LEAVE_MARGIN_MB` above its threshold for `LEAVE_AFTER_MS` and
    /// is not heading back below it.
    fn sample(&mut self, now_ms: u64, free: u32) -> Option<(Level, Level)> {
        while self.recent.front().is_some_and(|&(t, _)| now_ms.saturating_sub(t) > TREND_WINDOW_MS) {
            self.recent.pop_front();
        }
        self.recent.push_back((now_ms, free));
        let (t, f) = self.recent[0];
        let span = now_ms.saturating_sub(t);
        self.slope = if span >= TREND_MIN_SPAN_MS { (free as f64 - f as f64) / (span as f64 / 1000.0) } else { 0.0 };
        let was = self.level;
        let to = self.level_for(free.min(self.projected(free)));
        if to > was {
            self.level = to;
            self.above_since = None;
            return Some((was, to));
        }
        if was == Level::Green {
            return None;
        }
        let threshold = self.thresholds[was as usize - 1];
        if free > threshold + LEAVE_MARGIN_MB && self.projected(free) >= threshold {
            let since = *self.above_since.get_or_insert(now_ms);
            if now_ms - since >= LEAVE_AFTER_MS {
                self.level = was.below();
                // (the next level down waits its own while)
                self.above_since = Some(now_ms);
                return Some((was, self.level));
            }
        } else {
            self.above_since = None;
        }
        None
    }
}

static LEVEL: AtomicU8 = AtomicU8::new(Level::Green as u8);
/// u32::MAX: not sampled yet
static FREE_MB: AtomicU32 = AtomicU32::new(u32::MAX);
/// whether the level is acted on (`UCL_DMEM_GOVERNOR=log` only watches)
static ACTING: AtomicBool = AtomicBool::new(false);
static STARTED: OnceLock<()> = OnceLock::new();

/// The pressure level to act on now (one atomic load): green when only watching.
#[allow(dead_code)]
pub fn level() -> Level {
    if !ACTING.load(Ordering::Relaxed) {
        return Level::Green;
    }
    Level::ALL[LEVEL.load(Ordering::Relaxed) as usize & 3]
}

/// Whether the direct-memory governor is actively enforcing pressure levels (false when off or observe-only).
pub(in crate::hle::d3d12x) fn is_acting() -> bool {
    ACTING.load(Ordering::Relaxed)
}

/// Whether the level watched is soft or above, acted on or not: for work that only measures
/// and can wait (it is not when nothing watches).
pub fn short_of_memory() -> bool {
    LEVEL.load(Ordering::Relaxed) >= Level::Soft as u8
}

/// Free direct memory in MB at the last sample (None: not sampled, or not watched).
#[allow(dead_code)]
pub fn free() -> Option<u32> {
    Some(FREE_MB.load(Ordering::Relaxed)).filter(|&f| f != u32::MAX)
}

/// Real free direct memory in whole 2 MiB pieces (before the driver's 512 MiB + 5% Wine headroom
/// subtraction), as reported by Wine's optional `0x50575002` process info class (`None` when
/// unsupported or not yet sampled).
static REAL_FREE_MB: AtomicU32 = AtomicU32::new(u32::MAX);

pub fn real_free_mb() -> Option<u32> {
    Some(REAL_FREE_MB.load(Ordering::Relaxed)).filter(|&f| f != u32::MAX)
}

const REAL_DMEM_INFO_CLASS: u32 = 0x50575002;
const REAL_DMEM_MAGIC: u32 = 0x5057444d;
const REAL_DMEM_VERSION: u32 = 1;
const REAL_DMEM_BYTES: u32 = std::mem::size_of::<RealDmemSnapshot>() as u32;
const _: () = assert!(REAL_DMEM_BYTES == 40);

#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
struct RealDmemSnapshot {
    magic: u32,
    version: u32,
    bytes: u32,
    rc: i32,
    pieces_bytes: u64,
    largest_bytes: u64,
    pool_bytes: u64,
}

impl RealDmemSnapshot {
    fn valid(&self, status: i32, len: u32) -> bool {
        status == 0
            && len == REAL_DMEM_BYTES
            && self.magic == REAL_DMEM_MAGIC
            && self.version == REAL_DMEM_VERSION
            && self.bytes == REAL_DMEM_BYTES
            && self.rc == 0
            && self.pool_bytes > 0
            && self.pieces_bytes <= self.pool_bytes
    }

    fn pieces_mb(&self) -> u32 {
        u32::try_from(self.pieces_bytes >> 20).unwrap_or(u32::MAX)
    }
}

type NtQueryInfoProcessFn = unsafe extern "system" fn(isize, u32, *mut std::ffi::c_void, u32, *mut u32) -> i32;

const REAL_DMEM_STALE_AFTER: std::time::Duration = std::time::Duration::from_secs(5);

struct RealDmemProbe {
    query: Option<NtQueryInfoProcessFn>,
    last_ok: Option<std::time::Instant>,
}

impl RealDmemProbe {
    fn new(ps5: bool) -> Self {
        let query = if ps5 {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            // SAFETY: ntdll remains loaded for the lifetime of the process.
            unsafe {
                let module = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
                if module.is_null() {
                    None
                } else {
                    GetProcAddress(module, c"NtQueryInformationProcess".as_ptr().cast())
                        .map(|f| std::mem::transmute::<_, NtQueryInfoProcessFn>(f))
                }
            }
        } else {
            None
        };
        Self { query, last_ok: None }
    }

    fn sample(&mut self) -> Option<RealDmemSnapshot> {
        let query = self.query?;
        let mut s = RealDmemSnapshot::default();
        let mut len = 0u32;
        // SAFETY: -1 is the current process; `s` and `len` are valid for the call.
        let status = unsafe { query(-1, REAL_DMEM_INFO_CLASS, std::ptr::addr_of_mut!(s).cast(), REAL_DMEM_BYTES, &mut len) };
        if s.valid(status, len) {
            return Some(s);
        }
        if matches!(status as u32, 0xc0000002 | 0xc0000003 | 0xc00000bb) {
            self.query = None;
            crate::xlog_info!("D3D12.X: real dmem free query not supported by this Wine");
        }
        None
    }

    fn poll_at(&mut self, now: std::time::Instant) {
        if let Some(s) = self.sample() {
            self.last_ok = Some(now);
            REAL_FREE_MB.store(s.pieces_mb(), Ordering::Relaxed);
        } else if self.last_ok.is_some_and(|t| now.duration_since(t) >= REAL_DMEM_STALE_AFTER) {
            self.last_ok = None;
            REAL_FREE_MB.store(u32::MAX, Ordering::Relaxed);
        }
    }

    fn poll(&mut self) {
        self.poll_at(std::time::Instant::now());
    }
}

/// Start watching when `UCL_DMEM_GOVERNOR` says so for this adapter (`adapter`: its name).
pub(super) fn start(device: &ID3D12Device, adapter: &str) {
    let ps5 = crate::util::under_wine() && super::vram::adapter_is_ps5(adapter);
    let mode = mode_for(std::env::var("UCL_DMEM_GOVERNOR").ok().as_deref(), ps5);
    if mode == Mode::Off {
        return;
    }
    let thresholds = thresholds_from(std::env::var("UCL_DMEM_GOVERNOR_MB").ok().as_deref());
    let luid = unsafe { device.GetAdapterLuid() };
    STARTED.get_or_init(|| {
        ACTING.store(mode == Mode::On, Ordering::Relaxed);
        let ballast_mb = if mode == Mode::On { ballast_mb_from(std::env::var("UCL_DMEM_BALLAST_MB").ok().as_deref()) } else { 0 };
        if ballast_mb > 0 && !crate::alloc_guard::set_ballast(ballast_mb << 20) {
            crate::xlog_warn!("D3D12.X: dmem governor: no {ballast_mb} MB ballast (VirtualAlloc failed)");
        }
        crate::xlog_info!(
            "D3D12.X: dmem governor {} ({}): soft {} / hard {} / critical {} MB free, {} MB of ballast for UCL's first failed allocation (UCL_DMEM_GOVERNOR=0 turns it off, UCL_DMEM_BALLAST_MB sets the ballast)",
            if mode == Mode::Observe { "observing" } else { "on" },
            if ps5 { "the PS5 adapter" } else { "UCL_DMEM_GOVERNOR" },
            thresholds[0], thresholds[1], thresholds[2],
            if crate::alloc_guard::ballast_held() { ballast_mb } else { 0 }
        );
        if let Err(e) = std::thread::Builder::new().name("ucl-dmem-governor".into()).spawn(move || run(luid, thresholds, ps5, mode)) {
            crate::xlog_warn!("D3D12.X: dmem governor: no thread ({e})");
        }
    });
}

fn run(luid: windows::Win32::Foundation::LUID, thresholds: [u32; 3], ps5: bool, mode: Mode) {
    use windows::Win32::Graphics::Dxgi::*;
    let adapter = unsafe { CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter3>(luid)) };
    let adapter = match adapter {
        Ok(a) => a,
        Err(e) => {
            crate::xlog_warn!("D3D12.X: dmem governor: no DXGI adapter to ask ({e}) – not watching");
            return;
        }
    };
    // (a GPU whose video memory is the system memory shows the one heap as both segments)
    let unified = unsafe { adapter.GetDesc1() }.is_ok_and(|d| d.DedicatedVideoMemory == d.SharedSystemMemory);
    let query = |group| unsafe {
        let mut i = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        adapter.QueryVideoMemoryInfo(0, group, &mut i).ok().map(|_| Segment { usage: i.CurrentUsage, budget: i.Budget })
    };
    let t0 = std::time::Instant::now();
    let mut page_tables = page_tables::Probe::new(ps5, mode);
    let mut real_dmem = RealDmemProbe::new(ps5);
    let mut tracker = Tracker::new(thresholds);
    let mut time_in = [0u64; 4];
    let (mut last_ms, mut line_ms, mut min_free, mut failed) = (0u64, 0u64, u32::MAX, 0u64);
    let mut recovered = (0u64, 0u64);
    // (free memory at each 5 s line, for the trend over a minute)
    let mut minute: std::collections::VecDeque<(u64, u32)> = std::collections::VecDeque::with_capacity(13);
    for i in 0u64.. {
        if i > 0 {
            std::thread::sleep(std::time::Duration::from_millis(SAMPLE_MS));
        }
        let now = t0.elapsed().as_millis() as u64;
        time_in[tracker.level as usize] += now - last_ms;
        last_ms = now;
        page_tables.poll(now);
        real_dmem.poll();
        let (Some(local), Some(non_local)) = (query(DXGI_MEMORY_SEGMENT_GROUP_LOCAL), query(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL)) else {
            // (no sample: the level stays where it is)
            failed += 1;
            continue;
        };
        let free = free_mb(local, non_local, unified);
        let got = crate::alloc_guard::recovered();
        if got != recovered {
            crate::xlog_warn!(
                "D3D12.X: dmem governor: {} of UCL's allocations or lazy page commits ({} KB) failed and were got after freeing the ballast; there is none left for the next one",
                got.0 - recovered.0, (got.1 - recovered.1) >> 10
            );
            recovered = got;
        }
        FREE_MB.store(free, Ordering::Relaxed);
        min_free = min_free.min(free);
        if let Some((was, to)) = tracker.sample(now, free) {
            LEVEL.store(to as u8, Ordering::Relaxed);
            if to > was && ACTING.load(Ordering::Relaxed) {
                let freed = super::texture_upload::trim_free_under_hard_pressure();
                crate::xlog_info!("D3D12.X: dmem {} idle upload released {} KiB", to.name(), freed >> 10);
            }
            let line = format!(
                "D3D12.X: dmem governor: {} -> {} at {free} MB free (heading for {} in {AHEAD_S} s, {:+.0} MB/s; local {} of a {} MB budget, non-local {} of {} MB)",
                was.name(), to.name(), tracker.projected(free), tracker.slope,
                local.usage >> 20, local.budget >> 20, non_local.usage >> 20, non_local.budget >> 20
            );
            if to > was { crate::xlog_warn!("{line}") } else { crate::xlog_info!("{line}") }
        }
        if tracker.level != Level::Green {
            super::memory_report::va_sweep::maybe_run_pressure_sweep(tracker.level, free);
        }
        if i == 0 {
            // (the first sample starts the minute's trend; the first line comes 5 s later)
            minute.push_back((now, free));
        }
        if now - line_ms >= 5000 {
            line_ms = now;
            minute.push_back((now, free));
            if minute.len() > 13 {
                minute.pop_front();
            }
            let &(t, f) = minute.front().unwrap();
            let per_minute = if now > t { (free as f64 - f as f64) / ((now - t) as f64 / 1000.0) } else { 0.0 };
            crate::xlog_info!(
                "D3D12.X: dmem governor (5 s): {}, {free} MB free (lowest {min_free}, {:+.0} MB/s, {:+.1} MB/s over {} s); time in green/soft/hard/critical {}/{}/{}/{} s{}",
                tracker.level.name(), tracker.slope, per_minute, (now - t) / 1000,
                time_in[0] / 1000, time_in[1] / 1000, time_in[2] / 1000, time_in[3] / 1000,
                if failed > 0 { format!("; {failed} samples failed") } else { String::new() }
            );
            min_free = u32::MAX;
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod real_dmem_tests {
    use super::*;

    fn good() -> RealDmemSnapshot {
        RealDmemSnapshot {
            magic: REAL_DMEM_MAGIC,
            version: REAL_DMEM_VERSION,
            bytes: REAL_DMEM_BYTES,
            rc: 0,
            pieces_bytes: 1472u64 << 20,
            largest_bytes: 512u64 << 20,
            pool_bytes: 12u64 << 30,
        }
    }

    #[test]
    fn real_dmem_snapshot_validates_fields_and_converts_mb() {
        let s = good();
        assert!(s.valid(0, REAL_DMEM_BYTES));
        assert_eq!(s.pieces_mb(), 1472);
        assert!(RealDmemSnapshot { pieces_bytes: 0, ..s }.valid(0, REAL_DMEM_BYTES));
        assert_eq!(RealDmemSnapshot { pieces_bytes: 0, ..s }.pieces_mb(), 0);
        assert!(!s.valid(-1, REAL_DMEM_BYTES));
        assert!(!s.valid(0, REAL_DMEM_BYTES - 1));
        for bad in [
            RealDmemSnapshot::default(),
            RealDmemSnapshot { magic: 0, ..s },
            RealDmemSnapshot { version: 2, ..s },
            RealDmemSnapshot { bytes: 32, ..s },
            RealDmemSnapshot { rc: -1, ..s },
            RealDmemSnapshot { pool_bytes: 0, ..s },
            RealDmemSnapshot { pieces_bytes: s.pool_bytes + 1, ..s },
        ] {
            assert!(!bad.valid(0, REAL_DMEM_BYTES), "expected invalid: {bad:?}");
        }
    }

    #[test]
    fn real_dmem_probe_disables_itself_on_unsupported_class() {
        unsafe extern "system" fn unsupported(
            _: isize,
            _: u32,
            _: *mut std::ffi::c_void,
            _: u32,
            _: *mut u32,
        ) -> i32 {
            0xc0000003u32 as i32
        }
        let mut p = RealDmemProbe { query: Some(unsupported), last_ok: None };
        assert!(p.sample().is_none());
        assert!(p.query.is_none());
    }

    #[test]
    fn real_dmem_probe_resets_after_5s_without_valid_sample() {
        unsafe extern "system" fn ok(
            _: isize,
            _: u32,
            out: *mut std::ffi::c_void,
            _: u32,
            len: *mut u32,
        ) -> i32 {
            let s = good();
            std::ptr::write(out.cast::<RealDmemSnapshot>(), s);
            *len = REAL_DMEM_BYTES;
            0
        }
        unsafe extern "system" fn fail(
            _: isize,
            _: u32,
            _: *mut std::ffi::c_void,
            _: u32,
            _: *mut u32,
        ) -> i32 {
            -1
        }
        let t0 = std::time::Instant::now();
        let mut p = RealDmemProbe { query: Some(ok), last_ok: None };
        p.poll_at(t0);
        assert_eq!(real_free_mb(), Some(1472));
        p.query = Some(fail);
        p.poll_at(t0 + std::time::Duration::from_secs(4));
        assert_eq!(real_free_mb(), Some(1472), "still fresh under 5 s");
        p.poll_at(t0 + std::time::Duration::from_secs(5));
        assert_eq!(real_free_mb(), None, "must reset to unknown at >= 5 s");
    }
}

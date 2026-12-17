//! `UCL_TRACE_MEMORY=1`: the system's and the process's memory every 50 ms, beside the GPU history.
//!
//! The device removals of the trivps-a kind came with RAM starved (28 MB available at the least)
//! and nothing said when that was. With the switch, a thread of its own takes a sample every 50 ms
//! (not the history's fence sampler: a fence query of that one can stand in the driver while RAM is
//! at its least). The least available RAM is kept with its time, and the longest gap between two
//! samples, so a stretch the thread itself stood is seen (said in the removal report and at the
//! end). With the GPU history (`UCL_DRED` or `UCL_SUBMIT_MARKERS`) a line goes into it every 4th
//! time, and every time while less than `LOW_MB` is available. (Every time would be 20 events a
//! second, which over a 25 min run pushes 30 000 events through the history's ring, the submits and
//! mappings the report is for among them; every 4th is a sixth of that, and the starved stretches,
//! the ones that matter, keep every sample.)

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// available RAM under which every sample goes into the history
const LOW_MB: u64 = 512;
/// a sample of these goes into the history regardless
const EVERY: u64 = 4;

/// Whether `UCL_TRACE_MEMORY=1`. Read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("UCL_TRACE_MEMORY").ok().as_deref().map(str::trim), Some("1" | "true" | "on")))
}

/// One look at memory, in MB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Sample {
    pub(super) available: u64,
    pub(super) commit: u64,
    pub(super) commit_limit: u64,
    pub(super) private: u64,
    pub(super) working_set: u64,
}

impl Sample {
    pub(super) fn line(&self) -> String {
        format!(
            "memory: RAM available {} MB, system commit {} of {} MB, process private {} MB, working set {} MB",
            self.available, self.commit, self.commit_limit, self.private, self.working_set
        )
    }
}

/// GlobalMemoryStatusEx and K32GetProcessMemoryInfo (two system calls, no lock of UCL's).
pub(super) fn take() -> Option<Sample> {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    const MB: u64 = 1 << 20;
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = std::mem::size_of_val(&m) as u32;
        if GlobalMemoryStatusEx(&mut m) == 0 {
            return None;
        }
        let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        c.cb = std::mem::size_of_val(&c) as u32;
        if K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut c as *mut _ as *mut _, c.cb) == 0 {
            return None;
        }
        // (the page file total is the commit limit, what is left of it the commit not used)
        Some(Sample {
            available: m.ullAvailPhys / MB,
            commit: m.ullTotalPageFile.saturating_sub(m.ullAvailPageFile) / MB,
            commit_limit: m.ullTotalPageFile / MB,
            private: c.PrivateUsage as u64 / MB,
            working_set: c.WorkingSetSize as u64 / MB,
        })
    }
}

/// The least available RAM seen, and when.
pub(super) struct Least {
    mb: AtomicU64,
    at: AtomicU64,
}

impl Least {
    pub(super) const fn new() -> Self {
        Self { mb: AtomicU64::new(u64::MAX), at: AtomicU64::new(0) }
    }

    /// `mb` available at `at`: kept when it is the least yet (the first of equal ones stays).
    pub(super) fn note(&self, mb: u64, at: f64) -> bool {
        // (one sampler writes; a lost race between two would only keep the other's minimum)
        if mb >= self.mb.load(Ordering::Relaxed) {
            return false;
        }
        self.at.store(at.to_bits(), Ordering::Relaxed);
        self.mb.store(mb, Ordering::Release);
        true
    }

    pub(super) fn get(&self) -> Option<(u64, f64)> {
        match self.mb.load(Ordering::Acquire) {
            u64::MAX => None,
            mb => Some((mb, f64::from_bits(self.at.load(Ordering::Relaxed)))),
        }
    }

    pub(super) fn line(&self) -> Option<String> {
        self.get().map(|(mb, at)| format!("least RAM {mb} MB at {at:.3} s"))
    }
}

static LEAST: Least = Least::new();

/// When the sampler last took a sample, and the longest gap between two (one writer: the sampler).
pub(super) struct Cadence {
    last: AtomicU64,
    gap: AtomicU64,
    gap_end: AtomicU64,
}

impl Cadence {
    pub(super) const fn new() -> Self {
        Self { last: AtomicU64::new(0), gap: AtomicU64::new(0), gap_end: AtomicU64::new(0) }
    }

    /// A sample at `now`.
    pub(super) fn note(&self, now: f64) {
        let last = f64::from_bits(self.last.load(Ordering::Relaxed));
        if last > 0.0 && now - last > f64::from_bits(self.gap.load(Ordering::Relaxed)) {
            self.gap.store((now - last).to_bits(), Ordering::Relaxed);
            self.gap_end.store(now.to_bits(), Ordering::Relaxed);
        }
        self.last.store(now.to_bits(), Ordering::Release);
    }

    /// The longest gap and the last sample's age at `now`.
    pub(super) fn line(&self, now: f64) -> String {
        let last = f64::from_bits(self.last.load(Ordering::Acquire));
        let gap = f64::from_bits(self.gap.load(Ordering::Relaxed));
        format!(
            "the longest gap between samples {:.0} ms, up to {:.3} s; the last sample {:.0} ms ago",
            gap * 1000.0,
            f64::from_bits(self.gap_end.load(Ordering::Relaxed)),
            (now - last).max(0.0) * 1000.0
        )
    }
}

static CADENCE: Cadence = Cadence::new();

/// Whether the sample of tick `n` with `available` MB goes into the history.
pub(super) fn kept(n: u64, available: u64) -> bool {
    n % EVERY == 0 || available < LOW_MB
}

/// The sampler's tick `n` at `now`: the minimum and the gap are kept; the sample when it goes
/// into the history. With the switch off, nothing.
pub(super) fn tick(n: u64, now: f64) -> Option<Sample> {
    if !on() {
        return None;
    }
    let s = take()?;
    CADENCE.note(now);
    tick_with(&LEAST, n, now, s)
}

fn tick_with(least: &Least, n: u64, now: f64, s: Sample) -> Option<Sample> {
    least.note(s.available, now);
    kept(n, s.available).then_some(s)
}

/// With the switch on: the least RAM so far and memory now into the log, for `why`.
pub fn log_least(why: &str) {
    if !on() {
        return;
    }
    let at = crate::log::uptime();
    let now = take().map(|s| format!("; now {}", s.line())).unwrap_or_default();
    match LEAST.line() {
        Some(l) => crate::xlog_error!("memory at {why}: {l} (UCL_TRACE_MEMORY, every 50 ms; {}){now}", CADENCE.line(at)),
        None => crate::xlog_error!("memory at {why}: no sample taken (UCL_TRACE_MEMORY){now}"),
    }
}

/// With the switch on, once the device is made: the sampler's thread. `into_history`: the GPU
/// history is kept (its hooks are in), and the samples it keeps go into it.
pub(super) fn start(into_history: bool) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if !on() {
        return;
    }
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("ucl-memory-sampler".into()).spawn(move || {
            let mut n = 0u64;
            loop {
                let now = crate::log::uptime();
                if let Some(s) = tick(n, now) {
                    if into_history {
                        super::gpu_history::note_memory(now, s);
                    }
                }
                n += 1;
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        });
    });
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-misc")]
    use super::*;

    fn sample(available: u64) -> Sample {
        Sample { available, commit: 23_456, commit_limit: 40_000, private: 9_000, working_set: 7_000 }
    }

    #[test]
    fn line_names_each_figure() {
        assert_eq!(
            sample(1234).line(),
            "memory: RAM available 1234 MB, system commit 23456 of 40000 MB, process private 9000 MB, working set 7000 MB"
        );
    }

    #[test]
    fn the_least_is_kept_with_its_time() {
        let least = Least::new();
        assert_eq!(least.get(), None);
        assert_eq!(least.line(), None);
        assert!(least.note(900, 1.0));
        assert!(!least.note(1000, 2.0));
        assert!(least.note(28, 138.4126));
        assert!(!least.note(28, 139.0), "an equal one later does not move the time");
        assert!(!least.note(500, 140.0));
        assert_eq!(least.get(), Some((28, 138.4126)));
        assert_eq!(least.line().as_deref(), Some("least RAM 28 MB at 138.413 s"));
    }

    #[test]
    fn every_fourth_sample_and_every_starved_one_go_into_the_history() {
        let kept_ticks: Vec<u64> = (0..9).filter(|&n| kept(n, 4096)).collect();
        assert_eq!(kept_ticks, [0, 4, 8]);
        assert!((0..9).all(|n| kept(n, LOW_MB - 1)));
        assert!(!kept(1, LOW_MB));
        let least = Least::new();
        assert_eq!(tick_with(&least, 1, 5.0, sample(2000)), None);
        assert_eq!(least.get(), Some((2000, 5.0)), "a sample not in the history still counts for the minimum");
        assert_eq!(tick_with(&least, 2, 5.05, sample(100)), Some(sample(100)));
        assert_eq!(least.get(), Some((100, 5.05)));
    }

    #[test]
    fn the_longest_gap_between_samples_is_kept() {
        let c = Cadence::new();
        c.note(1.0);
        c.note(1.05);
        c.note(3.55);
        c.note(3.6);
        assert_eq!(c.line(3.62), "the longest gap between samples 2500 ms, up to 3.550 s; the last sample 20 ms ago");
        // a sampler that stands shows in the last sample's age
        assert!(c.line(10.0).ends_with("the last sample 6400 ms ago"), "{}", c.line(10.0));
    }

    #[test]
    fn a_real_sample_is_plausible() {
        let s = take().expect("GlobalMemoryStatusEx / K32GetProcessMemoryInfo");
        assert!(s.commit_limit > 0 && s.commit <= s.commit_limit);
        assert!(s.working_set > 0 || s.private > 0);
    }

    #[test]
    fn with_the_switch_unset_no_sample_is_taken() {
        if std::env::var_os("UCL_TRACE_MEMORY").is_some() {
            return;
        }
        assert_eq!(tick(0, 1.0), None);
        assert_eq!(LEAST.get(), None);
    }
}

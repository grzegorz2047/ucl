//! PS5 Wine's optional table counters are independent of DXGI byte budgets.
//! A trial can limit idle uploads only. Never change admission of title resources.
use super::{Level, Mode};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

const INFO: u32 = 0x50575001;
const MAGIC: u32 = 0x50575054;
const VERSION: u32 = 1;
const BYTES: u32 = std::mem::size_of::<Snapshot>() as u32;
const _: () = assert!(BYTES == 32);

#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
struct Snapshot {
    magic: u32,
    version: u32,
    bytes: u32,
    rc: i32,
    cpu_total: i32,
    cpu_free: i32,
    gpu_total: i32,
    gpu_free: i32,
}

impl Snapshot {
    fn valid(&self, status: i32, len: u32) -> bool {
        let ok = |total, free| total > 0 && (0..=total).contains(&free);
        status == 0 && len == BYTES && self.magic == MAGIC && self.version == VERSION
            && self.bytes == BYTES && self.rc == 0 && ok(self.cpu_total, self.cpu_free)
            && ok(self.gpu_total, self.gpu_free)
    }

    // Trial thresholds expressed in fractions of the hardware limit. No conversion to MiB.
    fn pressure(&self) -> Level {
        let free = self.cpu_free as i64;
        let total = self.cpu_total as i64;
        if free * 64 <= total { Level::Critical }
        else if free * 16 <= total { Level::Hard }
        else { Level::Green }
    }
}

type Query = unsafe extern "system" fn(isize, u32, *mut std::ffi::c_void, u32, *mut u32) -> i32;

fn resolve() -> Option<Query> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: ntdll stays loaded for this process. Query has NtQueryInformationProcess's ABI.
    unsafe {
        let module = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        if module.is_null() { return None; }
        GetProcAddress(module, c"NtQueryInformationProcess".as_ptr().cast())
            .map(|f| std::mem::transmute::<_, Query>(f))
    }
}

fn setting(ps5: bool, governor: Mode, env: &str) -> Mode {
    match (ps5, governor, env.trim()) {
        (true, Mode::On, "1") => Mode::On,
        (true, Mode::Observe, "1") | (true, Mode::On | Mode::Observe, "log") => Mode::Observe,
        _ => Mode::Off,
    }
}

// One writer. A delayed or failed sample cannot leave a permanent cap behind.
static START: OnceLock<Instant> = OnceLock::new();
static LIMIT: AtomicU64 = AtomicU64::new(0);
fn clock_ms() -> u64 { START.get_or_init(Instant::now).elapsed().as_millis() as u64 }

fn encode(now: u64, level: Level) -> u64 {
    if level == Level::Green { return 0; }
    ((now + 3 * super::SAMPLE_MS) << 2) | level as u64
}
fn effective(base: Level, now: u64, token: u64) -> Level {
    if now >= token >> 2 { return base; }
    base.max(Level::ALL[(token & 3) as usize])
}

pub(in crate::hle::d3d12x) fn upload_level() -> Level {
    let base = super::level();
    let token = LIMIT.load(Ordering::Acquire);
    if token == 0 { base } else { effective(base, clock_ms(), token) }
}

pub(super) struct Probe {
    query: Option<Query>,
    mode: Mode,
    previous: Option<Level>,
    last_log: u64,
}

impl Probe {
    pub(super) fn new(ps5: bool, governor: Mode) -> Self {
        let mode = setting(ps5, governor, &std::env::var("UCL_PT_GOVERNOR").unwrap_or_default());
        let query = if mode == Mode::Off { None } else { resolve() };
        Self { mode, query, previous: None, last_log: 0 }
    }

    fn sample(&mut self) -> Option<Snapshot> {
        let query = self.query?;
        let mut s = Snapshot::default();
        let mut len = 0;
        // SAFETY: -1 is the current process. The output buffer and length are valid for this call.
        let status = unsafe { query(-1, INFO, std::ptr::addr_of_mut!(s).cast(), BYTES, &mut len) };
        if s.valid(status, len) { return Some(s); }
        if matches!(status as u32, 0xc0000002 | 0xc0000003 | 0xc00000bb) {
            self.query = None;
            crate::xlog_info!("D3D12.X: page table counters not supported by this Wine");
        }
        None
    }

    pub(super) fn poll(&mut self, now: u64) {
        if self.query.is_none() { return; }
        let Some(s) = self.sample() else {
            if self.mode == Mode::On { LIMIT.store(0, Ordering::Release); }
            self.previous = None;
            return;
        };
        let level = s.pressure();
        let mut released = 0;
        if self.mode == Mode::On {
            let time = clock_ms();
            let old = LIMIT.swap(encode(time, level), Ordering::AcqRel);
            if level > effective(Level::Green, time, old) {
                released = super::super::texture_upload::trim_free_under_hard_pressure();
            }
        }
        if self.previous != Some(level) || now.saturating_sub(self.last_log) >= 5000 || released > 0 {
            self.last_log = now;
            crate::xlog_info!(
                "D3D12.X: page tables cpu={}/{} gpu={}/{} free, pressure={} acting={} idle_upload_released={}",
                s.cpu_free, s.cpu_total, s.gpu_free, s.gpu_total, level.name(), self.mode == Mode::On, released
            );
        }
        self.previous = Some(level);
    }
}

#[cfg(all(test, feature = "t-d3d12x-misc"))]
mod tests {
    use super::*;
    fn good() -> Snapshot {
        Snapshot { magic: MAGIC, version: VERSION, bytes: BYTES, rc: 0, cpu_total: 16384, cpu_free: 0, gpu_total: 16384, gpu_free: 12229 }
    }
    #[test]
    fn zero_is_a_valid_reading_but_bad_counters_and_partial_replies_are_not() {
        let s = good();
        assert!(s.valid(0, 32));
        assert!(!s.valid(-1, 32));
        assert!(!s.valid(0, 31));
        for fail in [Snapshot::default(), Snapshot { magic: 0, ..s }, Snapshot { version: 2, ..s },
            Snapshot { bytes: 31, ..s }, Snapshot { rc: -1, ..s }, Snapshot { cpu_total: 0, ..s },
            Snapshot { cpu_free: -1, ..s }, Snapshot { cpu_free: 16385, ..s },
            Snapshot { gpu_total: -1, ..s }, Snapshot { gpu_free: 16385, ..s }] {
            assert!(!fail.valid(0, 32));
        }
    }
    #[test]
    fn cpu_watermarks_ignore_byte_and_gpu_headroom() {
        for (cpu_free, level) in [(2891, Level::Green), (1025, Level::Green), (1024, Level::Hard),
            (257, Level::Hard), (256, Level::Critical), (143, Level::Critical), (0, Level::Critical), (10, Level::Critical)] {
            assert_eq!(Snapshot { cpu_free, ..good() }.pressure(), level);
        }
        assert_eq!(Snapshot { cpu_free: i32::MAX, cpu_total: i32::MAX, gpu_free: 0, ..good() }.pressure(), Level::Green);
    }
    #[test]
    fn stale_pressure_expires_and_never_weakens_dmem() {
        let t = encode(77, Level::Critical);
        assert_eq!(effective(Level::Soft, 1576, t), Level::Critical);
        assert_eq!(effective(Level::Soft, 1577, t), Level::Soft);
        assert_eq!(effective(Level::Critical, 1, encode(0, Level::Hard)), Level::Critical);
        assert_eq!(effective(Level::Soft, 7, encode(7, Level::Green)), Level::Soft);
    }
    #[test]
    fn non_ps5_and_observe_never_act() {
        assert_eq!(setting(false, Mode::On, "1"), Mode::Off);
        assert_eq!(setting(true, Mode::On, ""), Mode::Off);
        assert_eq!(setting(true, Mode::Off, "1"), Mode::Off);
        assert_eq!(setting(true, Mode::Observe, "1"), Mode::Observe);
        assert_eq!(setting(true, Mode::On, "log"), Mode::Observe);
        assert_eq!(setting(true, Mode::On, "1"), Mode::On);
    }
    #[test]
    fn old_wine_stops_after_invalid_class() {
        unsafe extern "system" fn old(_: isize, _: u32, _: *mut std::ffi::c_void, _: u32, _: *mut u32) -> i32 { 0xc0000003u32 as i32 }
        let mut p = Probe { query: Some(old), mode: Mode::Observe, previous: None, last_log: 0 };
        assert!(p.sample().is_none());
        assert!(p.query.is_none());
    }
}

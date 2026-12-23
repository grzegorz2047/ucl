//! The performance counter of the Xbox 360 emulator.
//!
//! On the console the counter is the processor's time stamp counter. The emulator relies on
//! it: it divides by `QueryPerformanceFrequency` and multiplies `rdtsc` by the result to get
//! the guest's clocks. Windows counts at 10 MHz, which made those clocks run a few hundred
//! times too fast. Other titles keep the counter of Windows.
use super::BOOL;
use std::arch::x86_64::{__cpuid, _mm_lfence, _rdtsc};
use std::ffi::OsString;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use windows_sys::Win32::System::Performance as host;

static EMULATOR: AtomicBool = AtomicBool::new(false);
const CHILD_CLOCK: &str = "UCL_ERA_CHILD_CLOCK";

/// Called for the emulator's executable, before its imports are resolved.
pub(super) fn use_processor_clock() {
    EMULATOR.store(true, Ordering::Release);
}

/// Tells a helper process to use the same counter: the emulator's helper compares its own
/// with the values the emulator leaves in shared memory.
pub(super) fn child_setting() -> Option<(OsString, OsString)> {
    EMULATOR.load(Ordering::Acquire).then(|| (CHILD_CLOCK.into(), "1".into()))
}

pub(super) fn init_child() {
    if std::env::var_os(CHILD_CLOCK).is_some() {
        std::env::remove_var(CHILD_CLOCK);
        use_processor_clock();
    }
}

/// Ticks per second of the time stamp counter, measured once. `None` for other titles and on
/// a processor whose counter does not keep one rate.
fn processor_hz() -> Option<i64> {
    static HZ: OnceLock<Option<i64>> = OnceLock::new();
    if !EMULATOR.load(Ordering::Acquire) {
        return None;
    }
    *HZ.get_or_init(|| {
        let hz = measure();
        match hz {
            Some(hz) => crate::xlog_info!("performance counter: the processor's, {hz} Hz"),
            None => crate::xlog_warn!("performance counter: no constant processor clock, guest time will be wrong"),
        }
        hz
    })
}

fn measure() -> Option<i64> {
    let constant_rate = unsafe {
        __cpuid(0x8000_0000).eax >= 0x8000_0007 && __cpuid(0x8000_0007).edx & 1 << 8 != 0
    };
    let mut per_second = 0;
    if !constant_rate || unsafe { host::QueryPerformanceFrequency(&mut per_second) } == 0 || per_second <= 0 {
        return None;
    }
    let (tsc, qpc) = sample();
    std::thread::sleep(std::time::Duration::from_millis(20));
    let (tsc_now, qpc_now) = sample();
    let elapsed = qpc_now.checked_sub(qpc).filter(|&t| t > 0)?;
    let ticks = tsc_now.wrapping_sub(tsc);
    i64::try_from(ticks as u128 * per_second as u128 / elapsed as u128).ok().filter(|&hz| hz > 0)
}

/// Both counters at one moment: the closest of a few tries, in case the thread is interrupted.
fn sample() -> (u64, i64) {
    (0..8).map(|_| {
        let before = processor_ticks();
        let mut qpc = 0;
        unsafe { host::QueryPerformanceCounter(&mut qpc) };
        let took = processor_ticks().wrapping_sub(before);
        (took, before.wrapping_add(took / 2), qpc)
    }).min().map(|(_, tsc, qpc)| (tsc, qpc)).unwrap()
}

fn processor_ticks() -> u64 {
    unsafe {
        _mm_lfence();
        _rdtsc()
    }
}

pub unsafe extern "system" fn QueryPerformanceFrequency(out: *mut i64) -> BOOL {
    match processor_hz() {
        Some(hz) if !out.is_null() => {
            out.write_unaligned(hz);
            1
        }
        _ => host::QueryPerformanceFrequency(out),
    }
}

/// Has to count what [`QueryPerformanceFrequency`] says: the emulator also uses the two together.
pub unsafe extern "system" fn QueryPerformanceCounter(out: *mut i64) -> BOOL {
    if processor_hz().is_some() && !out.is_null() {
        out.write_unaligned(processor_ticks() as i64);
        return 1;
    }
    host::QueryPerformanceCounter(out)
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests {
    use super::*;
    use crate::gpu::recomp::runner::{child_skip, run_child_test};

    fn read(f: unsafe extern "system" fn(*mut i64) -> BOOL) -> i64 {
        let mut v = 0;
        assert_ne!(unsafe { f(&mut v) }, 0);
        v
    }

    /// Runs in its own process: the choice of the counter is made once per process.
    #[test]
    fn the_emulator_gets_the_processors_counter_and_its_rate() {
        const NAME: &str = "hle::kernelx::clock::tests::the_emulator_gets_the_processors_counter_and_its_rate";
        const CHILD: &str = "UCL_TEST_PROCESSOR_CLOCK";
        if std::env::var_os(CHILD).is_none() {
            return run_child_test(NAME, CHILD, "the emulator's performance counter");
        }
        let windows = read(host::QueryPerformanceFrequency);
        assert_eq!(read(QueryPerformanceFrequency), windows, "other titles keep the counter of Windows");
        assert_eq!(child_setting(), None);
        // A helper process gets the setting from the environment and passes it on.
        std::env::set_var(CHILD_CLOCK, "1");
        init_child();
        assert!(std::env::var_os(CHILD_CLOCK).is_none());
        assert_eq!(child_setting(), Some((CHILD_CLOCK.into(), "1".into())));
        let Some(hz) = processor_hz() else {
            child_skip("this processor has no constant-rate counter");
        };
        assert_eq!(read(QueryPerformanceFrequency), hz);
        let before = processor_ticks();
        let counter = read(QueryPerformanceCounter);
        assert!((before..=processor_ticks()).contains(&(counter as u64)));
        // One second by the counter is one second by Windows' clock.
        let (tsc, qpc) = sample();
        std::thread::sleep(std::time::Duration::from_millis(200));
        let (tsc_now, qpc_now) = sample();
        let ours = (tsc_now - tsc) as f64 / hz as f64;
        let theirs = (qpc_now - qpc) as f64 / windows as f64;
        assert!((ours / theirs - 1.0).abs() < 0.001, "{ours} s against {theirs} s");
    }
}

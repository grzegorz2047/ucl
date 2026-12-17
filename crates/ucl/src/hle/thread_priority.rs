//! Opt-in thread priority controls for UCL:
//!
//! 1. `UCL_RECORD_PRIORITY=1` (default `0`): elevates the frame's serial critical path — BOTH
//!    title command-list recording / submission threads AND UCL's frame-critical worker threads —
//!    to `THREAD_PRIORITY_HIGHEST`. Boosting only title recording threads without also boosting
//!    the layer's submission/frame workers shifts contention onto the layer workers and worsens
//!    tail frame hitches; both sides therefore share a single switch and per-thread once-only TLS
//!    guard using Windows' `GetCurrentThread()` pseudo-handle (no duplicated handles, zero handle
//!    leaks, no affinity mask mutation).
//! 2. `UCL_CLAMP_TIME_CRITICAL` (default off; `"1"`/`"on"`/`"true"` enables): clamps incoming
//!    title `SetThreadPriority(..., THREAD_PRIORITY_TIME_CRITICAL)` (`15`) calls down to
//!    `THREAD_PRIORITY_ABOVE_NORMAL` (`1`) in `kernelx` so title worker threads cannot starve
//!    DWM/UCL/OS threads on 6–8 core PCs, without altering any other priority level.
//! 3. `UCL_AUDIO_MMCSS` (default off; `"1"`/`"on"`/`"true"` enables): registers a verified
//!    dedicated single-caller `XAPU_PROCESS` thread with Windows MMCSS `"Audio"` via dynamically
//!    loaded `avrt.dll` (`LoadLibraryW` + `GetProcAddress`, graceful no-op when unavailable e.g.
//!    minimal Wine). Because UCL has no dedicated audio-mixing thread and `XApuEnqueueCommand`
//!    runs synchronously on the title's caller thread, promotion requires the same OS thread ID to
//!    be the sole `XAPU_PROCESS` caller for `XAPU_MMCSS_EXCLUSIVE_STREAK` (`64`) consecutive calls;
//!    if a second thread ever calls `XAPU_PROCESS` (e.g. a general job pool), multi-thread mode
//!    latches permanently so no thread is promoted and any already-registered thread reverts on its
//!    next call. Active handles are wrapped in an RAII [`MmcssGuard`] that calls
//!    `AvRevertMmThreadCharacteristics` on disqualification, `XApuDisconnect`, thread exit, or
//!    unwind. NEVER registers `"Games"` or `"Pro Audio"`, and NEVER touches GPU/render/present
//!    threads.

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(test)]
use std::sync::Arc;
use std::sync::{Mutex, OnceLock};

/// Parse `UCL_RECORD_PRIORITY` (default off; `"1"` enables).
pub(crate) fn parse_env(raw: Option<&str>) -> bool {
    raw.map(str::trim) == Some("1")
}

/// Parse an opt-in boolean environment variable (default `false`).
/// Accepts `"1"`, `"on"`, or `"true"` (trimmed, ASCII case-insensitive).
pub(crate) fn parse_opt_in_env(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let s = v.trim();
        s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true")
    })
}

/// NUL-terminated UTF-16 MMCSS task name `"Audio\0"`.
/// Applied only to a verified single-caller dedicated `XAPU_PROCESS` thread (never `"Games"`,
/// never `"Pro Audio"`, and never GPU/render/present/job-pool threads).
pub(crate) const MMCSS_TASK_AUDIO_W: [u16; 6] = [
    b'A' as u16,
    b'u' as u16,
    b'd' as u16,
    b'i' as u16,
    b'o' as u16,
    0,
];

/// Consecutive `XAPU_PROCESS` calls required from the exact same OS thread ID (with zero other
/// caller threads observed) before registering that dedicated audio-decoder thread with MMCSS
/// `"Audio"`.
pub(crate) const XAPU_MMCSS_EXCLUSIVE_STREAK: u32 = 64;

const AVRT_DLL_W: [u16; 9] = [
    b'a' as u16,
    b'v' as u16,
    b'r' as u16,
    b't' as u16,
    b'.' as u16,
    b'd' as u16,
    b'l' as u16,
    b'l' as u16,
    0,
];

pub(crate) type AvSetMmThreadCharacteristicsWFn =
    unsafe extern "system" fn(*const u16, *mut u32) -> *mut c_void;
pub(crate) type AvRevertMmThreadCharacteristicsFn =
    unsafe extern "system" fn(*mut c_void) -> i32;

#[derive(Clone, Copy)]
struct AvrtApi {
    set_characteristics: AvSetMmThreadCharacteristicsWFn,
    revert_characteristics: AvRevertMmThreadCharacteristicsFn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum XapuCallerDecision {
    /// Exclusive streak has not yet reached `XAPU_MMCSS_EXCLUSIVE_STREAK`; do not promote yet.
    Observing,
    /// Sole caller just reached `XAPU_MMCSS_EXCLUSIVE_STREAK`; promote this thread once.
    Promote,
    /// Sole caller was already evaluated at `XAPU_MMCSS_EXCLUSIVE_STREAK`; keep current state.
    KeepRegistered,
    /// Multiple distinct `XAPU_PROCESS` caller threads were observed; never promote, and revert
    /// any active MMCSS registration on the calling thread immediately.
    DisqualifiedRevert,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct XapuCallerTracker {
    owner_tid: u32,
    streak: u32,
    multi_thread_detected: bool,
}

impl XapuCallerTracker {
    pub(crate) const fn new() -> Self {
        Self { owner_tid: 0, streak: 0, multi_thread_detected: false }
    }

    /// Observe an `XAPU_PROCESS` call from OS thread ID `tid`.
    pub(crate) fn observe(&mut self, tid: u32) -> XapuCallerDecision {
        if self.multi_thread_detected {
            return XapuCallerDecision::DisqualifiedRevert;
        }
        if tid == 0 {
            return XapuCallerDecision::Observing;
        }
        if self.owner_tid == 0 {
            self.owner_tid = tid;
            self.streak = 1;
            return XapuCallerDecision::Observing;
        }
        if self.owner_tid != tid {
            self.multi_thread_detected = true;
            return XapuCallerDecision::DisqualifiedRevert;
        }
        if self.streak < XAPU_MMCSS_EXCLUSIVE_STREAK {
            self.streak += 1;
            if self.streak == XAPU_MMCSS_EXCLUSIVE_STREAK {
                XapuCallerDecision::Promote
            } else {
                XapuCallerDecision::Observing
            }
        } else {
            XapuCallerDecision::KeepRegistered
        }
    }

    /// Reset a single-thread exclusive streak when its owning thread disconnects `XApu`.
    /// Never clears `multi_thread_detected` once latched.
    pub(crate) fn on_disconnect(&mut self, tid: u32) {
        if !self.multi_thread_detected && self.owner_tid == tid {
            self.owner_tid = 0;
            self.streak = 0;
        }
    }
}

#[cfg(test)]
type TestHook = Box<dyn FnMut(&'static str, bool)>;

thread_local! {
    /// Whether this thread has already been evaluated/boosted while enabled.
    static BOOSTED: Cell<bool> = const { Cell::new(false) };
    /// Per-thread RAII MMCSS registration guard for a verified dedicated `XAPU_PROCESS` thread.
    static AUDIO_MMCSS: RefCell<Option<MmcssGuard>> = const { RefCell::new(None) };
    #[cfg(test)]
    static TEST_ENABLED: Cell<Option<bool>> = const { Cell::new(None) };
    #[cfg(test)]
    static TEST_HOOK: RefCell<Option<TestHook>> = const { RefCell::new(None) };
    #[cfg(test)]
    static TEST_CLAMP_ENABLED: Cell<Option<bool>> = const { Cell::new(None) };
    #[cfg(test)]
    static TEST_AUDIO_MMCSS_ENABLED: Cell<Option<bool>> = const { Cell::new(None) };
    #[cfg(test)]
    static TEST_AVRT_API: Cell<Option<Option<AvrtApi>>> = const { Cell::new(None) };
    #[cfg(test)]
    static TEST_CALLER_TRACKER: RefCell<Option<Arc<Mutex<XapuCallerTracker>>>> = const { RefCell::new(None) };
}

static TITLE_BOOSTS: AtomicU64 = AtomicU64::new(0);
static UCL_BOOSTS: AtomicU64 = AtomicU64::new(0);
static TITLE_TC_CLAMPS: AtomicU64 = AtomicU64::new(0);
static AUDIO_MMCSS_REGISTRATIONS: AtomicU64 = AtomicU64::new(0);
static AUDIO_MMCSS_MULTI_THREAD_LOGGED: AtomicBool = AtomicBool::new(false);
static XAPU_CALLER_TRACKER: Mutex<XapuCallerTracker> = Mutex::new(XapuCallerTracker::new());

/// Whether `UCL_RECORD_PRIORITY=1` is active for this process (or test thread override).
#[inline]
pub fn enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_ENABLED.with(Cell::get) {
        return ov;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_env(std::env::var("UCL_RECORD_PRIORITY").ok().as_deref());
        if on {
            crate::xlog_info!(
                "D3D12.X: UCL_RECORD_PRIORITY=1 – elevating title recording/submit threads and UCL frame workers to THREAD_PRIORITY_HIGHEST"
            );
        }
        on
    })
}

fn apply_highest_priority(role: &'static str, is_title: bool) -> bool {
    if !enabled() {
        return false;
    }
    if BOOSTED.with(Cell::get) {
        return false;
    }
    BOOSTED.with(|b| b.set(true));

    #[cfg(test)]
    {
        let hooked = TEST_HOOK.with(|h| {
            let mut slot = h.borrow_mut();
            if let Some(f) = slot.as_mut() {
                f(role, is_title);
                true
            } else {
                false
            }
        });
        if hooked {
            if is_title {
                TITLE_BOOSTS.fetch_add(1, Ordering::Relaxed);
            } else {
                UCL_BOOSTS.fetch_add(1, Ordering::Relaxed);
            }
            return true;
        }
    }

    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
        THREAD_PRIORITY_TIME_CRITICAL,
    };
    let applied = unsafe {
        let h = GetCurrentThread();
        let cur = GetThreadPriority(h);
        // Never downgrade a thread already running at HIGHEST..=TIME_CRITICAL.
        if (THREAD_PRIORITY_HIGHEST..=THREAD_PRIORITY_TIME_CRITICAL).contains(&cur) {
            false
        } else {
            SetThreadPriority(h, THREAD_PRIORITY_HIGHEST) != 0
        }
    };
    if applied {
        let counter = if is_title { &TITLE_BOOSTS } else { &UCL_BOOSTS };
        let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            crate::xlog_info!("D3D12.X: UCL_RECORD_PRIORITY: raised {role} thread to HIGHEST (#{n})");
        }
    }
    applied
}

/// Elevate the calling title recording / submission / present thread once when `UCL_RECORD_PRIORITY=1`.
#[inline]
pub fn boost_title_record_thread() -> bool {
    apply_highest_priority("title-record", true)
}

/// Elevate the calling UCL frame-critical worker thread once when `UCL_RECORD_PRIORITY=1`.
#[inline]
pub fn boost_xcl_frame_thread(name: &'static str) -> bool {
    apply_highest_priority(name, false)
}

/// Whether `UCL_CLAMP_TIME_CRITICAL` is active (default `false`; `"1"`/`"on"`/`"true"` enables).
#[inline]
pub fn clamp_time_critical_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_CLAMP_ENABLED.with(Cell::get) {
        return ov;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_opt_in_env(std::env::var("UCL_CLAMP_TIME_CRITICAL").ok().as_deref());
        if on {
            crate::xlog_info!(
                "kernelx: UCL_CLAMP_TIME_CRITICAL=1 – clamping title THREAD_PRIORITY_TIME_CRITICAL (15) to THREAD_PRIORITY_ABOVE_NORMAL (1)"
            );
        }
        on
    })
}

/// Clamp a title's requested Win32 thread priority when `UCL_CLAMP_TIME_CRITICAL` is active.
///
/// Only exact `THREAD_PRIORITY_TIME_CRITICAL` (`15`) is lowered to `THREAD_PRIORITY_ABOVE_NORMAL`
/// (`1`). All other priority values (including `THREAD_PRIORITY_HIGHEST` (`2`), `NORMAL` (`0`),
/// negative priorities, and background-mode flags `0x0001_0000`/`0x0002_0000`) pass through
/// unchanged.
#[inline]
pub(crate) const fn clamp_title_thread_priority(priority: i32, clamp_enabled: bool) -> i32 {
    if clamp_enabled
        && priority == windows_sys::Win32::System::Threading::THREAD_PRIORITY_TIME_CRITICAL
    {
        windows_sys::Win32::System::Threading::THREAD_PRIORITY_ABOVE_NORMAL
    } else {
        priority
    }
}

/// Apply the `UCL_CLAMP_TIME_CRITICAL` policy to an incoming title `SetThreadPriority` value.
pub fn sanitize_title_thread_priority(priority: i32) -> i32 {
    let effective = clamp_title_thread_priority(priority, clamp_time_critical_enabled());
    if effective != priority {
        let n = TITLE_TC_CLAMPS.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            crate::xlog_info!(
                "kernelx: UCL_CLAMP_TIME_CRITICAL: clamped title SetThreadPriority(TIME_CRITICAL={priority}) -> ABOVE_NORMAL({effective}) (#{n})"
            );
        }
    }
    effective
}

#[cfg(test)]
pub(crate) struct TestClampPriorityGuard {
    prev_enabled: Option<bool>,
}

#[cfg(test)]
impl TestClampPriorityGuard {
    pub(crate) fn enter(enabled: bool) -> Self {
        let prev_enabled = TEST_CLAMP_ENABLED.with(|c| c.replace(Some(enabled)));
        Self { prev_enabled }
    }
}

#[cfg(test)]
impl Drop for TestClampPriorityGuard {
    fn drop(&mut self) {
        TEST_CLAMP_ENABLED.with(|c| c.set(self.prev_enabled));
    }
}

fn with_caller_tracker<R>(f: impl FnOnce(&mut XapuCallerTracker) -> R) -> R {
    #[cfg(test)]
    if let Some(custom) = TEST_CALLER_TRACKER.with(|c| c.borrow().clone()) {
        let mut g = custom.lock().unwrap_or_else(|e| e.into_inner());
        return f(&mut g);
    }
    let mut g = XAPU_CALLER_TRACKER.lock().unwrap_or_else(|e| e.into_inner());
    f(&mut g)
}

fn load_avrt_api() -> Option<AvrtApi> {
    static API: OnceLock<Option<AvrtApi>> = OnceLock::new();
    *API.get_or_init(|| unsafe {
        use windows_sys::Win32::Foundation::FreeLibrary;
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

        let module = LoadLibraryW(AVRT_DLL_W.as_ptr());
        if module.is_null() {
            crate::xlog_info!(
                "xapu: UCL_AUDIO_MMCSS=1: avrt.dll unavailable – skipping MMCSS \"Audio\" registration"
            );
            return None;
        }
        let set_proc = GetProcAddress(module, b"AvSetMmThreadCharacteristicsW\0".as_ptr());
        let revert_proc = GetProcAddress(module, b"AvRevertMmThreadCharacteristics\0".as_ptr());
        match (set_proc, revert_proc) {
            (Some(set_fn), Some(revert_fn)) => Some(AvrtApi {
                set_characteristics: std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    AvSetMmThreadCharacteristicsWFn,
                >(set_fn),
                revert_characteristics: std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    AvRevertMmThreadCharacteristicsFn,
                >(revert_fn),
            }),
            _ => {
                crate::xlog_info!(
                    "xapu: UCL_AUDIO_MMCSS=1: avrt.dll missing MMCSS entry points – skipping registration"
                );
                let _ = FreeLibrary(module);
                None
            }
        }
    })
}

/// Whether `UCL_AUDIO_MMCSS` is active (default `false`; `"1"`/`"on"`/`"true"` enables).
#[inline]
pub fn audio_mmcss_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_AUDIO_MMCSS_ENABLED.with(Cell::get) {
        return ov;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_opt_in_env(std::env::var("UCL_AUDIO_MMCSS").ok().as_deref());
        if on {
            crate::xlog_info!(
                "xapu: UCL_AUDIO_MMCSS=1 – enabling exclusive-caller MMCSS \"Audio\" for dedicated XAPU_PROCESS thread ({XAPU_MMCSS_EXCLUSIVE_STREAK}-call streak)"
            );
        }
        on
    })
}

/// RAII guard for a Windows MMCSS `"Audio"` thread registration.
///
/// Automatically invokes `AvRevertMmThreadCharacteristics` on drop (including disqualification,
/// disconnect, thread exit, or unwind) when holding a non-null handle, and is a safe no-op for
/// null handles. Intentionally `!Send` and `!Sync` (via raw `*mut c_void`) because Windows
/// requires revert on the same thread that registered.
pub struct MmcssGuard {
    handle: *mut c_void,
    revert: AvRevertMmThreadCharacteristicsFn,
}

impl MmcssGuard {
    /// Wrap a raw MMCSS handle returned by `AvSetMmThreadCharacteristicsW`.
    /// Returns `None` if `handle` is null so callers never retain an inactive handle.
    pub(crate) fn from_raw(
        handle: *mut c_void,
        revert: AvRevertMmThreadCharacteristicsFn,
    ) -> Option<Self> {
        if handle.is_null() {
            None
        } else {
            Some(Self { handle, revert })
        }
    }

    /// Construct a null-handle guard for deterministic null-handle safety tests.
    #[cfg(test)]
    pub(crate) fn empty(revert: AvRevertMmThreadCharacteristicsFn) -> Self {
        Self { handle: std::ptr::null_mut(), revert }
    }

    /// Register the calling thread with MMCSS `"Audio"` using the supplied FFI pair.
    pub(crate) unsafe fn enter_audio_with(
        set_fn: AvSetMmThreadCharacteristicsWFn,
        revert_fn: AvRevertMmThreadCharacteristicsFn,
    ) -> Option<Self> {
        let mut task_index: u32 = 0;
        let handle = set_fn(MMCSS_TASK_AUDIO_W.as_ptr(), &mut task_index);
        Self::from_raw(handle, revert_fn)
    }

    /// Register the calling thread with MMCSS `"Audio"` via dynamically loaded `avrt.dll`.
    /// Returns `None` when `UCL_AUDIO_MMCSS` is disabled, `avrt.dll` is unavailable, or
    /// registration fails.
    pub fn enter_audio() -> Option<Self> {
        if !audio_mmcss_enabled() {
            return None;
        }
        #[cfg(test)]
        let api = match TEST_AVRT_API.with(Cell::get) {
            Some(override_api) => override_api?,
            None => load_avrt_api()?,
        };
        #[cfg(not(test))]
        let api = load_avrt_api()?;
        unsafe { Self::enter_audio_with(api.set_characteristics, api.revert_characteristics) }
    }

    /// Whether this guard holds an active (non-null) MMCSS registration handle.
    #[inline]
    pub fn is_active(&self) -> bool {
        !self.handle.is_null()
    }
}

impl Drop for MmcssGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let h = std::mem::replace(&mut self.handle, std::ptr::null_mut());
            unsafe {
                let _ = (self.revert)(h);
            }
        }
    }
}

/// Observe an `XAPU_PROCESS` call on the title's synchronous caller thread and, when
/// `UCL_AUDIO_MMCSS` is active, register MMCSS `"Audio"` only after the same OS thread ID has
/// been the sole caller for `XAPU_MMCSS_EXCLUSIVE_STREAK` (`64`) consecutive calls.
///
/// If a second thread ever calls `XAPU_PROCESS` (indicating a shared job pool rather than a
/// dedicated audio-decoder thread), multi-thread disqualification latches permanently so no
/// thread is promoted and any previously promoted thread reverts cleanly on its next call.
/// Held in TLS via [`MmcssGuard`] so `AvRevertMmThreadCharacteristics` also runs on disconnect,
/// thread exit, or unwind.
pub fn ensure_xapu_audio_mmcss() -> bool {
    if !audio_mmcss_enabled() {
        return false;
    }
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    match with_caller_tracker(|t| t.observe(tid)) {
        XapuCallerDecision::Observing | XapuCallerDecision::KeepRegistered => false,
        XapuCallerDecision::DisqualifiedRevert => {
            let dropped_guard = AUDIO_MMCSS.with(|slot| slot.borrow_mut().take());
            let reverted = dropped_guard.is_some();
            drop(dropped_guard);
            if !AUDIO_MMCSS_MULTI_THREAD_LOGGED.swap(true, Ordering::Relaxed) {
                crate::xlog_info!(
                    "xapu: UCL_AUDIO_MMCSS: multiple XAPU_PROCESS caller threads detected – disabling MMCSS \"Audio\" (reverted={reverted})"
                );
            }
            false
        }
        XapuCallerDecision::Promote => {
            let Some(guard) = MmcssGuard::enter_audio() else {
                return false;
            };
            let prev = AUDIO_MMCSS.with(|slot| slot.borrow_mut().replace(guard));
            drop(prev);
            let n = AUDIO_MMCSS_REGISTRATIONS.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                crate::xlog_info!(
                    "xapu: UCL_AUDIO_MMCSS: registered dedicated XAPU_PROCESS caller thread (tid={tid}) with MMCSS \"Audio\" after {XAPU_MMCSS_EXCLUSIVE_STREAK} exclusive calls (#{n})"
                );
            }
            true
        }
    }
}

/// Explicitly revert any MMCSS `"Audio"` registration held by the calling `XAPU_PROCESS` thread
/// (e.g. on `XApuDisconnect`) and reset its single-thread streak if not disqualified. Safe no-op
/// if this thread is not registered; if not called, the TLS [`MmcssGuard`] still reverts
/// automatically on thread exit or unwind.
pub fn revert_xapu_audio_mmcss() -> bool {
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    with_caller_tracker(|t| t.on_disconnect(tid));
    let guard = AUDIO_MMCSS.with(|slot| slot.borrow_mut().take());
    let had_guard = guard.is_some();
    drop(guard);
    had_guard
}

#[cfg(test)]
pub(crate) struct TestAudioMmcssGuard {
    prev_enabled: Option<bool>,
    prev_api: Option<Option<AvrtApi>>,
    prev_tracker: Option<Arc<Mutex<XapuCallerTracker>>>,
    prev_guard: Option<MmcssGuard>,
}

#[cfg(test)]
impl TestAudioMmcssGuard {
    pub(crate) fn enter(
        enabled: bool,
        api: Option<Option<(AvSetMmThreadCharacteristicsWFn, AvRevertMmThreadCharacteristicsFn)>>,
    ) -> Self {
        Self::enter_with_tracker(enabled, api, Arc::new(Mutex::new(XapuCallerTracker::new())))
    }

    pub(crate) fn enter_with_tracker(
        enabled: bool,
        api: Option<Option<(AvSetMmThreadCharacteristicsWFn, AvRevertMmThreadCharacteristicsFn)>>,
        tracker: Arc<Mutex<XapuCallerTracker>>,
    ) -> Self {
        let mapped = api.map(|inner| {
            inner.map(|(set_characteristics, revert_characteristics)| AvrtApi {
                set_characteristics,
                revert_characteristics,
            })
        });
        let prev_enabled = TEST_AUDIO_MMCSS_ENABLED.with(|c| c.replace(Some(enabled)));
        let prev_api = TEST_AVRT_API.with(|c| c.replace(mapped));
        let prev_tracker = TEST_CALLER_TRACKER.with(|c| c.borrow_mut().replace(tracker));
        let prev_guard = AUDIO_MMCSS.with(|s| s.borrow_mut().take());
        Self { prev_enabled, prev_api, prev_tracker, prev_guard }
    }
}

#[cfg(test)]
impl Drop for TestAudioMmcssGuard {
    fn drop(&mut self) {
        let current = AUDIO_MMCSS.with(|s| std::mem::replace(&mut *s.borrow_mut(), self.prev_guard.take()));
        drop(current);
        TEST_CALLER_TRACKER.with(|c| *c.borrow_mut() = self.prev_tracker.take());
        TEST_AVRT_API.with(|c| c.set(self.prev_api));
        TEST_AUDIO_MMCSS_ENABLED.with(|c| c.set(self.prev_enabled));
    }
}

#[cfg(test)]
pub(crate) struct TestRecordPriorityGuard {
    prev_enabled: Option<bool>,
    prev_boosted: bool,
    prev_hook: Option<TestHook>,
}

#[cfg(test)]
impl TestRecordPriorityGuard {
    pub(crate) fn enter(enabled: bool, hook: Option<TestHook>) -> Self {
        let prev_enabled = TEST_ENABLED.with(|c| c.replace(Some(enabled)));
        let prev_boosted = BOOSTED.with(|b| b.replace(false));
        let prev_hook = TEST_HOOK.with(|h| std::mem::replace(&mut *h.borrow_mut(), hook));
        Self { prev_enabled, prev_boosted, prev_hook }
    }
}

#[cfg(test)]
impl Drop for TestRecordPriorityGuard {
    fn drop(&mut self) {
        TEST_ENABLED.with(|c| c.set(self.prev_enabled));
        BOOSTED.with(|b| b.set(self.prev_boosted));
        TEST_HOOK.with(|h| *h.borrow_mut() = self.prev_hook.take());
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-core-host")]
    use super::*;

    #[test]
    fn parse_env_defaults_off_and_accepts_one() {
        assert!(!parse_env(None));
        assert!(!parse_env(Some("")));
        assert!(!parse_env(Some("0")));
        assert!(!parse_env(Some("false")));
        assert!(!parse_env(Some("2")));
        assert!(parse_env(Some("1")));
        assert!(parse_env(Some(" 1 ")));
    }

    #[test]
    fn disabled_is_noop_and_does_not_latch_tls_flag() {
        let calls: Arc<Mutex<Vec<(&'static str, bool)>>> = Arc::new(Mutex::new(Vec::new()));
        let c1 = Arc::clone(&calls);
        {
            let _g = TestRecordPriorityGuard::enter(
                false,
                Some(Box::new(move |role, is_title| c1.lock().unwrap().push((role, is_title)))),
            );
            assert!(!enabled());
            assert!(!boost_title_record_thread());
            assert!(!boost_xcl_frame_thread("ucl-defer-flush"));
            assert!(!BOOSTED.with(Cell::get), "disabled call must not latch BOOSTED");
            assert!(calls.lock().unwrap().is_empty());
        }
        // Enabling afterward on the same thread must still boost once.
        let c2 = Arc::clone(&calls);
        let _g = TestRecordPriorityGuard::enter(
            true,
            Some(Box::new(move |role, is_title| c2.lock().unwrap().push((role, is_title)))),
        );
        assert!(enabled());
        assert!(boost_title_record_thread());
        assert!(!boost_title_record_thread(), "second boost on same thread must be a no-op");
        assert_eq!(*calls.lock().unwrap(), vec![("title-record", true)]);
    }

    #[test]
    fn enabled_boosts_once_per_thread_for_both_title_and_xcl_sides() {
        let calls: Arc<Mutex<Vec<(&'static str, bool)>>> = Arc::new(Mutex::new(Vec::new()));

        let c_title = Arc::clone(&calls);
        let t_title = std::thread::spawn(move || {
            let _g = TestRecordPriorityGuard::enter(
                true,
                Some(Box::new(move |role, is_title| c_title.lock().unwrap().push((role, is_title)))),
            );
            assert!(boost_title_record_thread());
            assert!(!boost_title_record_thread());
        });

        let c_xcl = Arc::clone(&calls);
        let t_xcl = std::thread::spawn(move || {
            let _g = TestRecordPriorityGuard::enter(
                true,
                Some(Box::new(move |role, is_title| c_xcl.lock().unwrap().push((role, is_title)))),
            );
            assert!(boost_xcl_frame_thread("ucl-late-seal"));
            assert!(!boost_xcl_frame_thread("ucl-late-seal"));
        });

        t_title.join().unwrap();
        t_xcl.join().unwrap();

        let got = calls.lock().unwrap();
        assert_eq!(got.len(), 2);
        assert!(got.contains(&("title-record", true)));
        assert!(got.contains(&("ucl-late-seal", false)));
    }

    #[test]
    fn live_worker_thread_elevates_to_highest_and_never_downgrades_time_critical() {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
            THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_TIME_CRITICAL,
        };

        let t = std::thread::spawn(|| {
            let _g = TestRecordPriorityGuard::enter(true, None);
            unsafe {
                let h = GetCurrentThread();
                assert_eq!(GetThreadPriority(h), THREAD_PRIORITY_NORMAL);
                assert!(boost_xcl_frame_thread("ucl-test-worker"));
                assert_eq!(GetThreadPriority(h), THREAD_PRIORITY_HIGHEST);
                assert!(!boost_xcl_frame_thread("ucl-test-worker"));
            }
        });
        t.join().unwrap();

        // Already-HIGHEST thread skips redundant SetThreadPriority cleanly.
        let t_hi = std::thread::spawn(|| {
            let _g = TestRecordPriorityGuard::enter(true, None);
            unsafe {
                let h = GetCurrentThread();
                assert_ne!(SetThreadPriority(h, THREAD_PRIORITY_HIGHEST), 0);
                assert!(!boost_title_record_thread());
                assert_eq!(GetThreadPriority(h), THREAD_PRIORITY_HIGHEST);
                // Even if already TIME_CRITICAL (if permitted), priority is never lowered.
                let _ = SetThreadPriority(h, THREAD_PRIORITY_TIME_CRITICAL);
                let before = GetThreadPriority(h);
                BOOSTED.with(|b| b.set(false));
                let _ = boost_title_record_thread();
                assert!(GetThreadPriority(h) >= before);
            }
        });
        t_hi.join().unwrap();
    }

    #[test]
    fn parse_opt_in_env_defaults_off_and_accepts_one_on_true() {
        assert!(!parse_opt_in_env(None));
        assert!(!parse_opt_in_env(Some("")));
        assert!(!parse_opt_in_env(Some("   ")));
        assert!(!parse_opt_in_env(Some("0")));
        assert!(!parse_opt_in_env(Some("false")));
        assert!(!parse_opt_in_env(Some("FALSE")));
        assert!(!parse_opt_in_env(Some("off")));
        assert!(!parse_opt_in_env(Some("OFF")));
        assert!(!parse_opt_in_env(Some("no")));
        assert!(!parse_opt_in_env(Some("2")));
        assert!(!parse_opt_in_env(Some("yes")));

        assert!(parse_opt_in_env(Some("1")));
        assert!(parse_opt_in_env(Some(" 1 ")));
        assert!(parse_opt_in_env(Some("on")));
        assert!(parse_opt_in_env(Some("ON")));
        assert!(parse_opt_in_env(Some(" On ")));
        assert!(parse_opt_in_env(Some("true")));
        assert!(parse_opt_in_env(Some("TRUE")));
        assert!(parse_opt_in_env(Some(" True ")));
    }

    #[test]
    fn clamp_title_thread_priority_boundary_values() {
        use windows_sys::Win32::System::Threading::{
            THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_HIGHEST,
            THREAD_PRIORITY_IDLE, THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_NORMAL,
            THREAD_PRIORITY_TIME_CRITICAL,
        };

        // Sweep every integer in -15..=15 for both disabled (passthrough) and enabled (clamp TC).
        for p in THREAD_PRIORITY_IDLE..=THREAD_PRIORITY_TIME_CRITICAL {
            assert_eq!(clamp_title_thread_priority(p, false), p, "disabled must passthrough {p}");
            let expected = if p == THREAD_PRIORITY_TIME_CRITICAL {
                THREAD_PRIORITY_ABOVE_NORMAL
            } else {
                p
            };
            assert_eq!(
                clamp_title_thread_priority(p, true),
                expected,
                "enabled clamp mismatch for priority {p}"
            );
        }

        // Explicit named Win32 priorities.
        assert_eq!(
            clamp_title_thread_priority(THREAD_PRIORITY_TIME_CRITICAL, true),
            THREAD_PRIORITY_ABOVE_NORMAL
        );
        assert_eq!(
            clamp_title_thread_priority(THREAD_PRIORITY_HIGHEST, true),
            THREAD_PRIORITY_HIGHEST
        );
        assert_eq!(
            clamp_title_thread_priority(THREAD_PRIORITY_ABOVE_NORMAL, true),
            THREAD_PRIORITY_ABOVE_NORMAL
        );
        assert_eq!(
            clamp_title_thread_priority(THREAD_PRIORITY_NORMAL, true),
            THREAD_PRIORITY_NORMAL
        );
        assert_eq!(
            clamp_title_thread_priority(THREAD_PRIORITY_BELOW_NORMAL, true),
            THREAD_PRIORITY_BELOW_NORMAL
        );
        assert_eq!(
            clamp_title_thread_priority(THREAD_PRIORITY_LOWEST, true),
            THREAD_PRIORITY_LOWEST
        );
        assert_eq!(
            clamp_title_thread_priority(THREAD_PRIORITY_IDLE, true),
            THREAD_PRIORITY_IDLE
        );

        // Out-of-range and background-mode flags (> 15) must never be altered by clamping.
        for special in [16, -16, 0x0001_0000, 0x0002_0000, i32::MIN, i32::MAX] {
            assert_eq!(clamp_title_thread_priority(special, true), special);
            assert_eq!(clamp_title_thread_priority(special, false), special);
        }
    }

    #[test]
    fn sanitize_title_thread_priority_respects_toggle() {
        use windows_sys::Win32::System::Threading::{
            THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_IDLE,
            THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_TIME_CRITICAL,
        };

        {
            let _g = TestClampPriorityGuard::enter(false);
            assert!(!clamp_time_critical_enabled());
            assert_eq!(
                sanitize_title_thread_priority(THREAD_PRIORITY_TIME_CRITICAL),
                THREAD_PRIORITY_TIME_CRITICAL
            );
            assert_eq!(
                sanitize_title_thread_priority(THREAD_PRIORITY_HIGHEST),
                THREAD_PRIORITY_HIGHEST
            );
        }
        {
            let _g = TestClampPriorityGuard::enter(true);
            assert!(clamp_time_critical_enabled());
            assert_eq!(
                sanitize_title_thread_priority(THREAD_PRIORITY_TIME_CRITICAL),
                THREAD_PRIORITY_ABOVE_NORMAL
            );
            assert_eq!(
                sanitize_title_thread_priority(THREAD_PRIORITY_HIGHEST),
                THREAD_PRIORITY_HIGHEST
            );
            assert_eq!(
                sanitize_title_thread_priority(THREAD_PRIORITY_NORMAL),
                THREAD_PRIORITY_NORMAL
            );
            assert_eq!(
                sanitize_title_thread_priority(THREAD_PRIORITY_IDLE),
                THREAD_PRIORITY_IDLE
            );
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum FakeMmcssEvent {
        Set {
            tid: std::thread::ThreadId,
            task_utf16: Vec<u16>,
            initial_task_index: u32,
            handle: usize,
        },
        SetNull {
            tid: std::thread::ThreadId,
        },
        Revert {
            tid: std::thread::ThreadId,
            handle: usize,
        },
    }

    static FAKE_MMCSS_NEXT_HANDLE: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0x1000);
    static FAKE_MMCSS_EVENTS: Mutex<Vec<FakeMmcssEvent>> = Mutex::new(Vec::new());

    unsafe extern "system" fn fake_av_set(task_name: *const u16, task_index: *mut u32) -> *mut c_void {
        let mut task_utf16 = Vec::new();
        if !task_name.is_null() {
            for i in 0..64usize {
                let cu = *task_name.add(i);
                task_utf16.push(cu);
                if cu == 0 {
                    break;
                }
            }
        }
        let initial_task_index = if task_index.is_null() {
            u32::MAX
        } else {
            let v = *task_index;
            *task_index = 7;
            v
        };
        let handle = FAKE_MMCSS_NEXT_HANDLE.fetch_add(0x10, Ordering::Relaxed);
        FAKE_MMCSS_EVENTS.lock().unwrap_or_else(|e| e.into_inner()).push(FakeMmcssEvent::Set {
            tid: std::thread::current().id(),
            task_utf16,
            initial_task_index,
            handle,
        });
        handle as *mut c_void
    }

    unsafe extern "system" fn fake_av_set_null(_task_name: *const u16, _task_index: *mut u32) -> *mut c_void {
        FAKE_MMCSS_EVENTS.lock().unwrap_or_else(|e| e.into_inner()).push(FakeMmcssEvent::SetNull {
            tid: std::thread::current().id(),
        });
        std::ptr::null_mut()
    }

    unsafe extern "system" fn fake_av_revert(handle: *mut c_void) -> i32 {
        FAKE_MMCSS_EVENTS.lock().unwrap_or_else(|e| e.into_inner()).push(FakeMmcssEvent::Revert {
            tid: std::thread::current().id(),
            handle: handle as usize,
        });
        1
    }

    fn mmcss_events_for(tid: std::thread::ThreadId) -> Vec<FakeMmcssEvent> {
        FAKE_MMCSS_EVENTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|ev| match ev {
                FakeMmcssEvent::Set { tid: t, .. }
                | FakeMmcssEvent::SetNull { tid: t }
                | FakeMmcssEvent::Revert { tid: t, .. } => *t == tid,
            })
            .cloned()
            .collect()
    }

    #[test]
    fn mmcss_audio_wide_string_encoding() {
        let expected_task: Vec<u16> = "Audio".encode_utf16().chain(Some(0)).collect();
        assert_eq!(MMCSS_TASK_AUDIO_W.as_slice(), expected_task.as_slice());
        assert_eq!(MMCSS_TASK_AUDIO_W.len(), 6);
        assert_eq!(*MMCSS_TASK_AUDIO_W.last().unwrap(), 0);
        assert!(!MMCSS_TASK_AUDIO_W[..5].contains(&0));
        assert_eq!(String::from_utf16(&MMCSS_TASK_AUDIO_W[..5]).unwrap(), "Audio");

        let expected_dll: Vec<u16> = "avrt.dll".encode_utf16().chain(Some(0)).collect();
        assert_eq!(AVRT_DLL_W.as_slice(), expected_dll.as_slice());
    }

    #[test]
    fn xapu_caller_tracker_requires_exclusive_streak_and_latches_multi_thread() {
        // 1. Single exclusive caller: Observing for calls 1..=63, Promote on 64, KeepRegistered after.
        let mut t = XapuCallerTracker::new();
        assert_eq!(t.observe(0), XapuCallerDecision::Observing, "invalid tid 0 must not claim ownership");
        for i in 1..XAPU_MMCSS_EXCLUSIVE_STREAK {
            assert_eq!(t.observe(101), XapuCallerDecision::Observing, "call {i} must stay Observing");
            if i == 1 {
                assert_eq!(t.observe(0), XapuCallerDecision::Observing, "invalid tid 0 must not disqualify owner");
            }
        }
        assert_eq!(t.observe(101), XapuCallerDecision::Promote, "call 64 must Promote");
        assert_eq!(t.observe(101), XapuCallerDecision::KeepRegistered, "call 65 must KeepRegistered");
        assert_eq!(t.observe(101), XapuCallerDecision::KeepRegistered, "call 66 must KeepRegistered");

        // Unrelated thread disconnecting must NOT clear owner streak.
        t.on_disconnect(999);
        assert_eq!(t.observe(101), XapuCallerDecision::KeepRegistered);

        // Owning thread disconnecting resets single-thread streak cleanly.
        t.on_disconnect(101);
        for _ in 1..XAPU_MMCSS_EXCLUSIVE_STREAK {
            assert_eq!(t.observe(202), XapuCallerDecision::Observing);
        }
        assert_eq!(t.observe(202), XapuCallerDecision::Promote);

        // Second thread after promotion latches multi_thread_detected permanently and reverts owner.
        assert_eq!(t.observe(303), XapuCallerDecision::DisqualifiedRevert);
        assert_eq!(t.observe(202), XapuCallerDecision::DisqualifiedRevert);
        t.on_disconnect(202);
        assert!(t.multi_thread_detected, "disconnect must not clear multi-thread latch");
        assert_eq!(t.owner_tid, 202, "disconnect after multi-thread latch must leave owner_tid frozen");
        assert_eq!(t.streak, XAPU_MMCSS_EXCLUSIVE_STREAK);
        assert_eq!(t.observe(202), XapuCallerDecision::DisqualifiedRevert, "disconnect must not clear multi-thread latch");

        // 2. General job pool before streak threshold: never promotes.
        let mut pool = XapuCallerTracker::new();
        for _ in 0..(XAPU_MMCSS_EXCLUSIVE_STREAK / 2) {
            assert_eq!(pool.observe(11), XapuCallerDecision::Observing);
        }
        assert_eq!(pool.observe(22), XapuCallerDecision::DisqualifiedRevert);
        for _ in 0..(XAPU_MMCSS_EXCLUSIVE_STREAK * 2) {
            assert_eq!(pool.observe(11), XapuCallerDecision::DisqualifiedRevert);
        }
    }

    #[test]
    fn mmcss_guard_reverts_on_drop_and_unwind_and_handles_null_safely() {
        // 1. Normal RAII drop passes exact "Audio\0", task_index=0, and reverts exact handle.
        let t_drop = std::thread::spawn(|| {
            let g = unsafe { MmcssGuard::enter_audio_with(fake_av_set, fake_av_revert) }
                .expect("fake_av_set returns non-null handle");
            assert!(g.is_active());
            drop(g);
        });
        let tid_drop = t_drop.thread().id();
        t_drop.join().unwrap();
        let ev_drop = mmcss_events_for(tid_drop);
        assert_eq!(ev_drop.len(), 2, "{ev_drop:?}");
        let expected_task: Vec<u16> = MMCSS_TASK_AUDIO_W.to_vec();
        let h_drop = match &ev_drop[0] {
            FakeMmcssEvent::Set { tid, task_utf16, initial_task_index, handle } => {
                assert_eq!(*tid, tid_drop);
                assert_eq!(*task_utf16, expected_task);
                assert_eq!(*initial_task_index, 0);
                *handle
            }
            other => panic!("expected Set, got {other:?}"),
        };
        assert_eq!(ev_drop[1], FakeMmcssEvent::Revert { tid: tid_drop, handle: h_drop });

        // 2. Panic unwind still runs MmcssGuard::drop and reverts the handle.
        let t_unwind = std::thread::spawn(|| {
            let _g = unsafe { MmcssGuard::enter_audio_with(fake_av_set, fake_av_revert) }
                .expect("fake_av_set returns non-null handle");
            panic!("simulated audio thread unwind");
        });
        let tid_unwind = t_unwind.thread().id();
        assert!(t_unwind.join().is_err());
        let ev_unwind = mmcss_events_for(tid_unwind);
        assert_eq!(ev_unwind.len(), 2, "{ev_unwind:?}");
        let h_unwind = match &ev_unwind[0] {
            FakeMmcssEvent::Set { handle, .. } => *handle,
            other => panic!("expected Set, got {other:?}"),
        };
        assert_eq!(ev_unwind[1], FakeMmcssEvent::Revert { tid: tid_unwind, handle: h_unwind });

        // 3. Null handles never invoke revert (both failed registration and empty guard).
        let t_null = std::thread::spawn(|| {
            assert!(unsafe { MmcssGuard::enter_audio_with(fake_av_set_null, fake_av_revert) }.is_none());
            assert!(MmcssGuard::from_raw(std::ptr::null_mut(), fake_av_revert).is_none());
            let empty = MmcssGuard::empty(fake_av_revert);
            assert!(!empty.is_active());
            drop(empty);
        });
        let tid_null = t_null.thread().id();
        t_null.join().unwrap();
        let ev_null = mmcss_events_for(tid_null);
        assert_eq!(ev_null, vec![FakeMmcssEvent::SetNull { tid: tid_null }]);
    }

    #[test]
    fn mmcss_tls_lifecycle_toggle_streak_missing_avrt_and_thread_exit() {
        let t_toggle = std::thread::spawn(|| {
            let tid = std::thread::current().id();
            // Disabled default does not touch avrt.dll and does not advance exclusive streak.
            {
                let tracker = Arc::new(Mutex::new(XapuCallerTracker::new()));
                let _g = TestAudioMmcssGuard::enter_with_tracker(
                    false,
                    Some(Some((fake_av_set, fake_av_revert))),
                    Arc::clone(&tracker),
                );
                assert!(!audio_mmcss_enabled());
                assert!(MmcssGuard::enter_audio().is_none());
                for _ in 0..=XAPU_MMCSS_EXCLUSIVE_STREAK {
                    assert!(!ensure_xapu_audio_mmcss());
                }
                assert_eq!(tracker.lock().unwrap().streak, 0, "disabled call must not advance streak");
                assert!(mmcss_events_for(tid).is_empty());
            }
            // Enabling afterward requires full exclusive streak (64 calls), deduplicates, and reverts.
            {
                let _g = TestAudioMmcssGuard::enter(true, Some(Some((fake_av_set, fake_av_revert))));
                assert!(audio_mmcss_enabled());
                for i in 1..XAPU_MMCSS_EXCLUSIVE_STREAK {
                    assert!(!ensure_xapu_audio_mmcss(), "call {i} must not promote before streak");
                }
                assert!(mmcss_events_for(tid).is_empty());
                assert!(ensure_xapu_audio_mmcss(), "call 64 must promote dedicated caller");
                assert!(!ensure_xapu_audio_mmcss(), "call 65 must be a no-op");
                assert_eq!(mmcss_events_for(tid).len(), 1);
                assert!(revert_xapu_audio_mmcss());
                assert!(!revert_xapu_audio_mmcss(), "second revert must be a no-op");
            }
            // Missing avrt.dll fails soft cleanly at call 64 and does not retry on call 65.
            {
                let _g = TestAudioMmcssGuard::enter(true, Some(None));
                assert!(MmcssGuard::enter_audio().is_none());
                for _ in 0..=(XAPU_MMCSS_EXCLUSIVE_STREAK + 2) {
                    assert!(!ensure_xapu_audio_mmcss());
                }
                assert!(AUDIO_MMCSS.with(|s| s.borrow().is_none()));
            }
        });
        let tid_toggle = t_toggle.thread().id();
        t_toggle.join().unwrap();
        let ev_toggle = mmcss_events_for(tid_toggle);
        assert_eq!(ev_toggle.len(), 2, "{ev_toggle:?}");
        let h_toggle = match &ev_toggle[0] {
            FakeMmcssEvent::Set { handle, .. } => *handle,
            other => panic!("expected Set, got {other:?}"),
        };
        assert_eq!(ev_toggle[1], FakeMmcssEvent::Revert { tid: tid_toggle, handle: h_toggle });

        // TLS-stored MmcssGuard reverts automatically on thread exit even without explicit revert.
        let t_exit = std::thread::spawn(|| {
            thread_local! {
                static EXIT_GUARD: RefCell<Option<MmcssGuard>> = const { RefCell::new(None) };
            }
            let g = unsafe { MmcssGuard::enter_audio_with(fake_av_set, fake_av_revert) }
                .expect("fake_av_set returns non-null handle");
            EXIT_GUARD.with(|s| *s.borrow_mut() = Some(g));
        });
        let tid_exit = t_exit.thread().id();
        t_exit.join().unwrap();
        let ev_exit = mmcss_events_for(tid_exit);
        assert_eq!(ev_exit.len(), 2, "{ev_exit:?}");
        let h_exit = match &ev_exit[0] {
            FakeMmcssEvent::Set { handle, .. } => *handle,
            other => panic!("expected Set, got {other:?}"),
        };
        assert_eq!(ev_exit[1], FakeMmcssEvent::Revert { tid: tid_exit, handle: h_exit });
    }

    #[test]
    fn mmcss_multi_thread_disqualifies_and_reverts_promoted_thread_on_next_call() {
        // 1. Interleaved job-pool callers before threshold: neither thread is ever promoted.
        let pool_tracker = Arc::new(Mutex::new(XapuCallerTracker::new()));
        let pt1 = Arc::clone(&pool_tracker);
        let t_pool_a = std::thread::spawn(move || {
            let _g = TestAudioMmcssGuard::enter_with_tracker(
                true,
                Some(Some((fake_av_set, fake_av_revert))),
                pt1,
            );
            for _ in 0..10 {
                assert!(!ensure_xapu_audio_mmcss());
            }
        });
        let tid_pool_a = t_pool_a.thread().id();
        t_pool_a.join().unwrap();

        let pt2 = Arc::clone(&pool_tracker);
        let t_pool_b = std::thread::spawn(move || {
            let _g = TestAudioMmcssGuard::enter_with_tracker(
                true,
                Some(Some((fake_av_set, fake_av_revert))),
                pt2,
            );
            for _ in 0..=(XAPU_MMCSS_EXCLUSIVE_STREAK + 5) {
                assert!(!ensure_xapu_audio_mmcss());
            }
        });
        let tid_pool_b = t_pool_b.thread().id();
        t_pool_b.join().unwrap();
        assert!(mmcss_events_for(tid_pool_a).is_empty());
        assert!(mmcss_events_for(tid_pool_b).is_empty());

        // 2. Thread A earns 64 calls and promotes; Thread B arrives; Thread A reverts on next call.
        // Use mpsc channels (not Barrier) so a test failure/panic in either thread unblocks the
        // peer immediately on sender drop instead of deadlocking.
        let shared = Arc::new(Mutex::new(XapuCallerTracker::new()));
        let (tx_promoted, rx_promoted) = std::sync::mpsc::channel::<()>();
        let (tx_b_done, rx_b_done) = std::sync::mpsc::channel::<()>();

        let s_a = Arc::clone(&shared);
        let t_a = std::thread::spawn(move || {
            let tid = std::thread::current().id();
            let _g = TestAudioMmcssGuard::enter_with_tracker(
                true,
                Some(Some((fake_av_set, fake_av_revert))),
                s_a,
            );
            for _ in 1..XAPU_MMCSS_EXCLUSIVE_STREAK {
                assert!(!ensure_xapu_audio_mmcss());
            }
            assert!(ensure_xapu_audio_mmcss(), "sole caller promotes at call 64");
            assert_eq!(mmcss_events_for(tid).len(), 1);
            tx_promoted.send(()).unwrap();
            rx_b_done.recv().unwrap();
            // Next call on Thread A must immediately revert its MMCSS guard BEFORE guard drop.
            assert!(!ensure_xapu_audio_mmcss());
            assert_eq!(mmcss_events_for(tid).len(), 2, "promoted thread must revert on next call after second caller");
            assert!(AUDIO_MMCSS.with(|s| s.borrow().is_none()));
        });
        let tid_a = t_a.thread().id();

        let s_b = Arc::clone(&shared);
        let t_b = std::thread::spawn(move || {
            let _g = TestAudioMmcssGuard::enter_with_tracker(
                true,
                Some(Some((fake_av_set, fake_av_revert))),
                s_b,
            );
            rx_promoted.recv().unwrap();
            assert!(!ensure_xapu_audio_mmcss(), "second caller must not promote");
            tx_b_done.send(()).unwrap();
        });
        let tid_b = t_b.thread().id();

        t_a.join().unwrap();
        t_b.join().unwrap();

        assert!(mmcss_events_for(tid_b).is_empty(), "second caller must never touch avrt");
        let ev_a = mmcss_events_for(tid_a);
        assert_eq!(ev_a.len(), 2, "{ev_a:?}");
        let h_a = match &ev_a[0] {
            FakeMmcssEvent::Set { handle, .. } => *handle,
            other => panic!("expected Set, got {other:?}"),
        };
        assert_eq!(ev_a[1], FakeMmcssEvent::Revert { tid: tid_a, handle: h_a });
    }
}

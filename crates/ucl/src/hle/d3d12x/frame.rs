//! Console frame pacing: the device's frame clock (slots 78–81) and the flip tracking
//! `PresentX` feeds.
//!
//! A console title does not wait on a swap chain: it sets a frame interval
//! (`SetFrameIntervalX`, e.g. 16 667 µs), schedules frame events at an offset into each
//! interval (`ScheduleFrameEventX`: type 0 = the frame origin, 1 and 2 = further points of the
//! frame) and blocks on them (`WaitFrameEventX`, which hands out a frame token at the origin).
//! `PresentX` names the token of the frame it flips, `GetFrameStatisticsX` reports when that
//! frame's origin and flip happened. Semantics as observed on game B (UE) – arguments,
//! return codes, the ancillary handle block `{ u32 count; HANDLE* list @8; i32* signaled @0x10 }`.
//!
//! UCL runs the clock on a thread of its own (high-resolution waitable timer, the last
//! ~0.6 ms spun): at each event it releases the type's internal semaphore (origin) or sets its
//! event, and signals the title's ancillary handles. Not locked to the monitor's vblank.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows_sys::Win32::Foundation::{CloseHandle, DuplicateHandle, DUPLICATE_SAME_ACCESS, HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows_sys::Win32::System::Threading::{
    CreateEventW, CreateSemaphoreW, CreateWaitableTimerExW, GetCurrentProcess, GetCurrentThread, ReleaseSemaphore, SetEvent, SetThreadPriority,
    SetWaitableTimer, WaitForMultipleObjects, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, INFINITE, THREAD_PRIORITY_TIME_CRITICAL, TIMER_ALL_ACCESS,
};

use crate::util::{HRESULT, S_OK};

const S_FALSE: HRESULT = 1;
/// what ScheduleFrameEventX returns when it starts the clock
const STARTED_CLOCK: HRESULT = 0x1000_0000;
const E_FAIL: HRESULT = 0x8000_4005u32 as i32;
const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;
/// frame event types: 0 origin, 1 and 2 further points of the frame
const TYPES: usize = 3;
const ORIGIN_SEMAPHORE_MAX: i32 = 4;
/// WaitFrameEventX flags
const WAIT_ALL: u32 = 1;
const TOKEN_ON_TIMEOUT: u32 = 2;
/// ScheduleFrameEventX flags
const UNSCHEDULE: u32 = 1;
const TOKEN_MASK: u64 = 0xFFFF_FFFF_FFFF;
const KNOWN_TOKENS: usize = 64;
const FLIPPED_KEEP: usize = 64;

/// `UCL_FRAME_INTERVAL_US`: optional override for the console frame clock interval (µs).
/// - unset: honor the title's `SetFrameIntervalX` interval (default)
/// - `0` / `uncapped` / `off`: uncap `WaitFrameEventX` (return immediately with a fresh token)
/// - positive µs (e.g. `8333` for 120 Hz, `4167` for 240 Hz): clamp the clock's effective interval
///   to `min(requested, override)` (at least 1000 µs so the clock thread never busy-spins).
pub fn parse_interval_override(raw: Option<&str>) -> Option<u32> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    if s.eq_ignore_ascii_case("uncapped") || s.eq_ignore_ascii_case("off") {
        return Some(0);
    }
    s.parse::<u32>().ok()
}

fn interval_override() -> Option<u32> {
    static OVERRIDE: OnceLock<Option<u32>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| parse_interval_override(std::env::var("UCL_FRAME_INTERVAL_US").ok().as_deref()))
}

/// `UCL_FLIP_WAIT_GPU`: opt-in (default OFF). When `1` / `true` / `on`, `GetFrameStatisticsX`
/// reports `E_FAIL` while a token's attached present GPU fence has not yet reached its signaled
/// value, latching `flip_qpc` once GPU completion (or `u64::MAX` `DeviceRemoved`) is observed.
pub(super) fn parse_flip_wait_gpu(raw: Option<&str>) -> bool {
    let Some(s) = raw else { return false };
    let t = s.trim();
    t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on")
}

fn flip_wait_gpu() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_flip_wait_gpu(std::env::var("UCL_FLIP_WAIT_GPU").ok().as_deref());
        if on {
            crate::xlog_info!(
                "D3D12.X: frame: UCL_FLIP_WAIT_GPU=1 enabled (GetFrameStatisticsX waits for present GPU fence)"
            );
        }
        on
    })
}

/// Effective clock thread interval (µs): `None` means uncapped (handled in `wait_frame_event_x`).
pub fn effective_clock_interval_us(requested_us: u32, override_us: Option<u32>) -> Option<u32> {
    if requested_us == 0 {
        return None;
    }
    match override_us {
        None => Some(requested_us),
        Some(0) => None,
        Some(ov) => Some(ov.min(requested_us).max(1000)),
    }
}

/// Frame intervals the console accepts (µs, with the rounding a title may use); the 120 Hz
/// ones (8 333, 25 000) only on a display that runs at 120 Hz.
pub fn interval_valid(len_us: u32, high_refresh: bool) -> bool {
    // either side of the nominal length: 1_000_000 / 60 = 16 666 and 16 667 are both 60 Hz
    let near = |base: u32, span: u32| len_us.abs_diff(base) <= span;
    if near(8333, 9) || near(25000, 25) {
        return high_refresh;
    }
    near(16667, 16) || near(33333, 34) || near(41667, 42) || near(50000, 49) || near(66667, 67)
}

/// The first deadline `base + offset + k·interval` after `after`.
pub fn next_deadline(base: i64, interval: i64, offset: i64, after: i64) -> i64 {
    if interval <= 0 {
        return i64::MAX;
    }
    let first = base + offset;
    if after < first {
        return first;
    }
    first + ((after - first) / interval + 1) * interval
}

/// The title's ancillary handles of a frame event, duplicated. Closed when neither the schedule
/// nor the clock thread holds them any more: the thread signals them outside the clock's lock,
/// and a handle closed under it meanwhile could be another object's by then (#103).
struct Handles(Vec<HANDLE>);

impl Drop for Handles {
    fn drop(&mut self) {
        for &h in &self.0 {
            unsafe { CloseHandle(h) };
        }
    }
}

unsafe impl Send for Handles {}
unsafe impl Sync for Handles {}

struct Kind {
    /// semaphore (origin) or auto-reset event the clock signals
    internal: HANDLE,
    offset_us: u32,
    /// the title's ancillary handles, duplicated
    extra: Arc<Handles>,
    scheduled: bool,
}

struct Clock {
    interval_us: u32,
    active: bool,
    kinds: [Kind; TYPES],
    /// bumped on every change: the clock thread re-plans
    generation: u64,
    base_qpc: i64,
}

unsafe impl Send for Clock {}

/// Minimal fence-completion interface so `FlipTable` works identically with real D3D12 fences
/// (`ID3D12Fence`) and deterministic in-memory test doubles without requiring a GPU device.
trait FlipFence {
    fn completed_value(&self) -> u64;
}

struct SendFence(ID3D12Fence);

// SAFETY: D3D12 fences are free-threaded (`GetCompletedValue` and COM `Release` are safe from
// any thread).
unsafe impl Send for SendFence {}

impl FlipFence for SendFence {
    fn completed_value(&self) -> u64 {
        unsafe { self.0.GetCompletedValue() }
    }
}

struct FlippedEntry<F> {
    token: u64,
    origin_qpc: i64,
    submitted_qpc: i64,
    flip_qpc: Option<i64>,
    present_seq: u64,
    fence: Option<(F, u64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueryOutcome {
    NotFound,
    PendingGpu {
        completed: u64,
        target: u64,
        age: u64,
    },
    Flipped {
        origin_qpc: i64,
        flip_qpc: i64,
        age: u64,
        incomplete_fence: Option<(u64, u64)>,
    },
}

struct FlipTable<F> {
    entries: VecDeque<FlippedEntry<F>>,
}

impl<F> FlipTable<F> {
    const fn new() -> Self {
        Self { entries: VecDeque::new() }
    }

    fn record(
        &mut self,
        token: u64,
        origin_qpc: i64,
        now_qpc: i64,
        present_seq: u64,
        fence: Option<(F, u64)>,
    ) -> Option<FlippedEntry<F>> {
        let flip_qpc = if fence.is_none() { Some(now_qpc) } else { None };
        self.entries.push_back(FlippedEntry {
            token,
            origin_qpc,
            submitted_qpc: now_qpc,
            flip_qpc,
            present_seq,
            fence,
        });
        if self.entries.len() > FLIPPED_KEEP {
            self.entries.pop_front()
        } else {
            None
        }
    }
}

impl<F: FlipFence> FlipTable<F> {
    fn query(
        &mut self,
        token: u64,
        current_present_seq: u64,
        wait_gpu: bool,
        now_qpc: impl FnOnce() -> i64,
    ) -> (QueryOutcome, Option<F>) {
        let Some(entry) = self.entries.iter_mut().rev().find(|e| e.token == token) else {
            return (QueryOutcome::NotFound, None);
        };
        let age = current_present_seq.saturating_sub(entry.present_seq);
        let mut released_fence = None;
        let mut incomplete_fence = None;
        let fence_status = entry
            .fence
            .as_ref()
            .map(|(fence, value)| (fence.completed_value(), *value));
        if let Some((completed, value)) = fence_status {
            // `u64::MAX` signals `DXGI_ERROR_DEVICE_REMOVED`: treat as complete/released so
            // `GetFrameStatisticsX` never deadlocks on device removal.
            if completed != u64::MAX && completed < value {
                if wait_gpu {
                    return (QueryOutcome::PendingGpu { completed, target: value, age }, None);
                }
                incomplete_fence = Some((completed, value));
            } else {
                released_fence = entry.fence.take().map(|(f, _)| f);
            }
        }
        let flip_qpc = if wait_gpu {
            *entry.flip_qpc.get_or_insert_with(now_qpc)
        } else {
            *entry.flip_qpc.get_or_insert(entry.submitted_qpc)
        };
        (
            QueryOutcome::Flipped {
                origin_qpc: entry.origin_qpc,
                flip_qpc,
                age,
                incomplete_fence,
            },
            released_fence,
        )
    }
}

/// Always-on lightweight telemetry for `GetFrameStatisticsX`:
/// - `incomplete_fence_hits` (`STATS_INCOMPLETE_FENCE_HITS`): queries hitting a token whose
///   attached present GPU fence is still incomplete (`completed != u64::MAX && completed < value`)
/// - `age_buckets`: queried token age in presents (`0, 1, 2, 3, 4+`)
struct FlipTelemetry {
    incomplete_fence_hits: AtomicU64,
    age_buckets: [AtomicU64; 5],
}

impl FlipTelemetry {
    const fn new() -> Self {
        Self {
            incomplete_fence_hits: AtomicU64::new(0),
            age_buckets: [const { AtomicU64::new(0) }; 5],
        }
    }

    #[inline]
    fn record_age(&self, age: u64) {
        self.age_buckets[age.min(4) as usize].fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn record_incomplete(&self) -> u64 {
        self.incomplete_fence_hits.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn snapshot(&self) -> (u64, [u64; 5]) {
        (
            self.incomplete_fence_hits.load(Ordering::Relaxed),
            self.age_buckets.each_ref().map(|a| a.load(Ordering::Relaxed)),
        )
    }
}

fn query_flip_stats<F: FlipFence>(
    table: &mut FlipTable<F>,
    telemetry: &FlipTelemetry,
    token: u64,
    current_present_seq: u64,
    wait_gpu: bool,
    now_qpc: impl FnOnce() -> i64,
) -> (Option<(i64, i64)>, Option<F>, Option<(u64, u64, u64)>) {
    let (outcome, released) = table.query(token, current_present_seq, wait_gpu, now_qpc);
    match outcome {
        QueryOutcome::NotFound => (None, released, None),
        QueryOutcome::PendingGpu { completed, target, age } => {
            telemetry.record_age(age);
            let hit = telemetry.record_incomplete();
            (None, released, (hit == 1).then_some((completed, target, age)))
        }
        QueryOutcome::Flipped { origin_qpc, flip_qpc, age, incomplete_fence } => {
            telemetry.record_age(age);
            let first_incomplete = incomplete_fence.and_then(|(c, v)| {
                let hit = telemetry.record_incomplete();
                (hit == 1).then_some((c, v, age))
            });
            (Some((origin_qpc, flip_qpc)), released, first_incomplete)
        }
    }
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);
/// (token, qpc of the origin it was issued at)
static ISSUED: Mutex<VecDeque<(u64, i64)>> = Mutex::new(VecDeque::new());
/// Monotonic present sequence bumped on every `mark_flipped_with_fence(token != 0)`.
static PRESENT_SEQ: AtomicU64 = AtomicU64::new(0);
/// Always-on flip-fence readiness and queried token age telemetry.
static FLIP_TELEMETRY: FlipTelemetry = FlipTelemetry::new();
/// Flipped frame records (token, origin/flip QPC, present sequence, optional GPU fence).
static FLIPPED: Mutex<FlipTable<SendFence>> = Mutex::new(FlipTable::new());
static LAST_ORIGIN: AtomicI64 = AtomicI64::new(0);
/// qpc of the origins the clock released and no WaitFrameEventX has consumed yet (the origin
/// semaphore counts up to ORIGIN_SEMAPHORE_MAX): each token gets its own frame's origin, not
/// the latest one (#103 – with 2–3 frames in flight the statistics named a newer frame's)
static ORIGINS: Mutex<VecDeque<i64>> = Mutex::new(VecDeque::new());

/// The clock's origin `now`: the origin semaphore `sem` released, `now` queued in `q` for the
/// wait it wakes (`take_origin`); `after_release` runs in between (a test's pause). The queue
/// stays locked across both, so a woken wait takes its origin only once it is queued (released
/// first, it found the queue empty and took a newer QPC, and the next wait this older origin).
/// false: the semaphore is full (ORIGIN_SEMAPHORE_MAX pending) – an origin lost to the title too.
unsafe fn publish_origin(q: &Mutex<VecDeque<i64>>, sem: HANDLE, now: i64, after_release: impl FnOnce()) -> bool {
    let mut o = q.lock().unwrap();
    if ReleaseSemaphore(sem, 1, std::ptr::null_mut()) == 0 {
        return false;
    }
    after_release();
    o.push_back(now);
    while o.len() > ORIGIN_SEMAPHORE_MAX as usize {
        o.pop_front();
    }
    true
}

/// The origin a wait the origin semaphore woke consumes (`publish_origin`).
fn take_origin(q: &Mutex<VecDeque<i64>>) -> Option<i64> {
    q.lock().unwrap().pop_front()
}
static THREAD: AtomicBool = AtomicBool::new(false);

pub fn qpc() -> i64 {
    let mut v = 0i64;
    unsafe { QueryPerformanceCounter(&mut v) };
    v
}

fn qpf() -> i64 {
    static F: OnceLock<i64> = OnceLock::new();
    *F.get_or_init(|| {
        let mut v = 0i64;
        unsafe { QueryPerformanceFrequency(&mut v) };
        v.max(1)
    })
}

fn ticks(us: i64) -> i64 {
    us * qpf() / 1_000_000
}

/// the monitor runs at 120 Hz or more
fn high_refresh() -> bool {
    use windows::Win32::Graphics::Gdi::{EnumDisplaySettingsW, DEVMODEW, ENUM_CURRENT_SETTINGS};
    static HIGH: OnceLock<bool> = OnceLock::new();
    *HIGH.get_or_init(|| unsafe {
        let mut dm = DEVMODEW { dmSize: std::mem::size_of::<DEVMODEW>() as u16, ..Default::default() };
        EnumDisplaySettingsW(windows::core::PCWSTR::null(), ENUM_CURRENT_SETTINGS, &mut dm).as_bool() && dm.dmDisplayFrequency >= 119
    })
}

fn wake() -> HANDLE {
    static W: OnceLock<usize> = OnceLock::new();
    *W.get_or_init(|| unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) } as usize) as HANDLE
}

fn with<R>(f: impl FnOnce(&mut Clock) -> R) -> R {
    let mut g = CLOCK.lock().unwrap();
    let c = g.get_or_insert_with(|| {
        let kind = |i: usize| Kind {
            internal: unsafe {
                if i == 0 {
                    CreateSemaphoreW(std::ptr::null(), 0, ORIGIN_SEMAPHORE_MAX, std::ptr::null())
                } else {
                    CreateEventW(std::ptr::null(), 0, 0, std::ptr::null())
                }
            },
            offset_us: 0,
            extra: Arc::new(Handles(Vec::new())),
            scheduled: false,
        };
        Clock { interval_us: 0, active: false, kinds: [kind(0), kind(1), kind(2)], generation: 0, base_qpc: 0 }
    });
    f(c)
}

/// device #78 SetFrameIntervalX(output, length µs, periodicity, flags)
pub unsafe extern "system" fn set_frame_interval_x(_this: *mut std::ffi::c_void, _output: *mut std::ffi::c_void, len_us: u32, periodicity: u32, flags: u32) -> HRESULT {
    if len_us != 0 && !interval_valid(len_us, high_refresh()) {
        crate::xlog_warn!("D3D12.X: SetFrameIntervalX({len_us} µs) – not an interval of this display");
        return E_INVALIDARG;
    }
    with(|c| {
        if c.interval_us != len_us {
            c.kinds[0].scheduled = false;
            if c.active && len_us != 0 {
                c.base_qpc = qpc();
            }
        }
        c.interval_us = len_us;
        if len_us == 0 {
            c.active = false;
            for k in c.kinds.iter_mut() {
                k.scheduled = false;
            }
        }
        c.generation += 1;
    });
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| match interval_override() {
        Some(0) => crate::xlog_info!("D3D12.X: frame interval {len_us} µs requested (UCL_FRAME_INTERVAL_US=0 – uncapped, periodicity {periodicity}, flags {flags:#x})"),
        Some(ov) => {
            let eff = effective_clock_interval_us(len_us, Some(ov)).unwrap_or(0);
            crate::xlog_info!("D3D12.X: frame interval {len_us} µs requested → {eff} µs effective (UCL_FRAME_INTERVAL_US={ov}, periodicity {periodicity}, flags {flags:#x})");
        }
        None => crate::xlog_info!("D3D12.X: frame interval {len_us} µs (periodicity {periodicity}, flags {flags:#x})"),
    });
    SetEvent(wake());
    S_FALSE
}

// Writability and stack-handle fast paths adapted from PR #2692 by Decodere.
fn is_writable_protect(protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_READWRITE, PAGE_WRITECOPY};
    matches!(protect & 0xFF, PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)
}

/// Fast-path working-set check for `[p, end)`: a definite answer for resident pages, otherwise
/// `None` so `writable` can inspect the virtual-memory regions without touching the pages.
fn resident_and_writable(p: usize, end: usize) -> Option<bool> {
    use windows_sys::Win32::System::Memory::PAGE_GUARD;
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    const MAX_PAGES: usize = 16;
    let first = p >> 12;
    let pages = ((end - 1) >> 12) - first + 1;
    if pages > MAX_PAGES {
        return None;
    }
    let mut ws: [PSAPI_WORKING_SET_EX_INFORMATION; MAX_PAGES] = unsafe { std::mem::zeroed() };
    for (k, e) in ws[..pages].iter_mut().enumerate() {
        e.VirtualAddress = ((first + k) << 12) as *mut std::ffi::c_void;
    }
    let size = (pages * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32;
    if unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), ws.as_mut_ptr() as *mut std::ffi::c_void, size) } == 0 {
        return None;
    }
    let mut all_resident = true;
    for e in &ws[..pages] {
        let flags = unsafe { e.VirtualAttributes.Flags };
        let protect = ((flags >> 4) & 0x7FF) as u32;
        if flags & 1 != 0 && protect != 0 {
            if protect & PAGE_GUARD != 0 || !is_writable_protect(protect) {
                return Some(false);
            }
        } else {
            all_resident = false;
        }
    }
    all_resident.then_some(true)
}

/// Whether `[p, p + len)` is committed, unguarded and writable without touching any page.
fn writable(p: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD};
    if p == 0 || len == 0 || len > 256 << 20 {
        return false;
    }
    let Some(end) = p.checked_add(len) else { return false };
    // (pages committed on first use, reserved to the OS: committed for the write that follows)
    crate::hle::kernelx::lazy::ensure_sparse(p, len);
    if let Some(ok) = resident_and_writable(p, end) {
        return ok;
    }
    let mut cur = p;
    while cur < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let n = unsafe { VirtualQuery(cur as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
        if n == 0 || mbi.State != MEM_COMMIT || mbi.Protect & PAGE_GUARD != 0 || !is_writable_protect(mbi.Protect) {
            return false;
        }
        let Some(next) = (mbi.BaseAddress as usize).checked_add(mbi.RegionSize) else { return false };
        if next <= cur {
            return false;
        }
        cur = next;
    }
    true
}

/// Stack-allocated ancillary handles (at most `MAXIMUM_WAIT_OBJECTS - 1`).
struct AncillaryHandles {
    handles: [HANDLE; 63],
    len: usize,
}

impl std::ops::Deref for AncillaryHandles {
    type Target = [HANDLE];
    fn deref(&self) -> &[HANDLE] {
        &self.handles[..self.len]
    }
}

impl IntoIterator for AncillaryHandles {
    type Item = HANDLE;
    type IntoIter = std::iter::Take<std::array::IntoIter<HANDLE, 63>>;
    fn into_iter(self) -> Self::IntoIter {
        self.handles.into_iter().take(self.len)
    }
}

/// the handles of an ancillary block `{ u32 count; HANDLE* list @8; i32* signaled @0x10 }`
unsafe fn ancillary(block: *const u8) -> Result<AncillaryHandles, HRESULT> {
    let mut out = AncillaryHandles { handles: [std::ptr::null_mut(); 63], len: 0 };
    if block.is_null() {
        return Ok(out);
    }
    if !crate::gpu::shader::readable(block as usize, 16) {
        return Err(E_INVALIDARG);
    }
    let count = (block as *const u32).read_unaligned() as usize;
    if count == 0 {
        return Ok(out);
    }
    let list = (block.add(8) as *const usize).read_unaligned();
    if count > 63 || !crate::gpu::shader::readable(list, count * 8) {
        return Err(E_INVALIDARG);
    }
    for (i, slot) in out.handles[..count].iter_mut().enumerate() {
        *slot = (list as *const HANDLE).add(i).read_unaligned();
    }
    out.len = count;
    Ok(out)
}

unsafe fn note_signaled(block: *const u8, index: i32) {
    if block.is_null() || !crate::gpu::shader::readable(block as usize, 0x18) {
        return;
    }
    let out = (block.add(0x10) as *const usize).read_unaligned();
    if writable(out, 4) {
        (out as *mut i32).write_unaligned(index);
    }
}

/// device #79 ScheduleFrameEventX(type, offset µs, ancillary, flags)
pub unsafe extern "system" fn schedule_frame_event_x(_this: *mut std::ffi::c_void, ty: u32, offset_us: u32, block: *const u8, flags: u32) -> HRESULT {
    trace_calls(format_args!("ScheduleFrameEventX(type {ty}, offset {offset_us} µs, block {block:p}, flags {flags:#x})"));
    let unschedule = flags & UNSCHEDULE != 0;
    let invalid = with(|c| c.interval_us == 0 || ty as usize >= TYPES || (!c.active && ty != 0) || (unschedule && (ty == 0 || !c.kinds[0].scheduled)));
    if invalid {
        return E_INVALIDARG;
    }
    let handles = match ancillary(block) {
        Ok(h) => h,
        Err(e) => return e,
    };
    let mut dups = Vec::with_capacity(handles.len());
    if !unschedule {
        for h in handles {
            let mut d: HANDLE = std::ptr::null_mut();
            if DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &mut d, 0, 0, DUPLICATE_SAME_ACCESS) == 0 {
                dups.into_iter().for_each(|d| {
                    CloseHandle(d);
                });
                return E_FAIL;
            }
            dups.push(d);
        }
    }
    let hr = with(|c| {
        let mut hr = S_FALSE;
        if !c.active {
            c.active = true;
            c.base_qpc = qpc();
            hr = STARTED_CLOCK;
        }
        let interval = c.interval_us.max(1);
        let k = &mut c.kinds[ty as usize];
        // the previous handles close with their last holder (the clock thread may be signalling them)
        k.extra = Arc::new(Handles(dups));
        if unschedule {
            k.scheduled = false;
        } else {
            k.offset_us = offset_us % interval;
            k.scheduled = true;
        }
        c.generation += 1;
        hr
    });
    if !THREAD.swap(true, Ordering::SeqCst) {
        let _ = std::thread::Builder::new().name("ucl-frame-clock".into()).spawn(clock_thread);
    }
    SetEvent(wake());
    hr
}

/// `UCL_ACTIVITY`: WaitFrameEventX calls, their timeouts, GetFrameStatisticsX calls, and those
/// that found no flip yet
static ACTIVITY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

struct FlipStatsLogState {
    last_logged_at: Option<std::time::Instant>,
    last_calls: u64,
    last_not_flipped: u64,
    last_incomplete: u64,
    last_ages: [u64; 5],
}

static FLIP_STATS_LOG: Mutex<FlipStatsLogState> = Mutex::new(FlipStatsLogState {
    last_logged_at: None,
    last_calls: 0,
    last_not_flipped: 0,
    last_incomplete: 0,
    last_ages: [0; 5],
});

/// Emit a concise telemetry line summarizing `GetFrameStatisticsX` GPU-fence readiness and
/// queried token age histogram (`0, 1, 2, 3, 4+` presents) whenever new queries occurred since
/// the previous emission (rate-limited so `activity()` and `presentx` milestones never spam).
pub(super) fn log_flip_stats_summary(source: &str) {
    let calls = ACTIVITY[2].load(Ordering::Relaxed);
    if calls == 0 {
        return;
    }
    let not_flipped = ACTIVITY[3].load(Ordering::Relaxed);
    let (incomplete, ages) = FLIP_TELEMETRY.snapshot();
    let delta = {
        let Ok(mut st) = FLIP_STATS_LOG.try_lock() else { return };
        if calls == st.last_calls {
            return;
        }
        let now = std::time::Instant::now();
        if st
            .last_logged_at
            .is_some_and(|t| now.duration_since(t) < std::time::Duration::from_millis(1500))
        {
            return;
        }
        let d_calls = calls.saturating_sub(st.last_calls);
        let d_not_flipped = not_flipped.saturating_sub(st.last_not_flipped);
        let d_incomplete = incomplete.saturating_sub(st.last_incomplete);
        let d_ages: [u64; 5] = std::array::from_fn(|i| ages[i].saturating_sub(st.last_ages[i]));
        st.last_logged_at = Some(now);
        st.last_calls = calls;
        st.last_not_flipped = not_flipped;
        st.last_incomplete = incomplete;
        st.last_ages = ages;
        (d_calls, d_not_flipped, d_incomplete, d_ages)
    };
    let (d_calls, d_not_flipped, d_incomplete, d_ages) = delta;
    crate::xlog_info!(
        "frame flip-fence ({source}): +{d_calls} stats (+{d_not_flipped} not flipped, +{d_incomplete} incomplete GPU fence; total incomplete={incomplete}), token age +[0:{}, 1:{}, 2:{}, 3:{}, 4+:{}] (total [0:{}, 1:{}, 2:{}, 3:{}, 4+:{}], wait_gpu={})",
        d_ages[0],
        d_ages[1],
        d_ages[2],
        d_ages[3],
        d_ages[4],
        ages[0],
        ages[1],
        ages[2],
        ages[3],
        ages[4],
        if flip_wait_gpu() { 1 } else { 0 }
    );
}

pub fn activity() -> [u64; 4] {
    log_flip_stats_summary("activity");
    ACTIVITY.each_ref().map(|a| a.load(Ordering::Relaxed))
}

/// device #80 WaitFrameEventX(type, timeout ms, ancillary, flags, token in/out)
/// `UCL_TRACE_FRAME_EVENTS`: the title's frame-event calls (the first 40)
fn trace_calls(what: std::fmt::Arguments) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static N: AtomicU64 = AtomicU64::new(0);
    if *ON.get_or_init(|| std::env::var_os("UCL_TRACE_FRAME_EVENTS").is_some()) && N.fetch_add(1, Ordering::Relaxed) < 40 {
        crate::xlog_info!("frame events: {what}");
    }
}

pub unsafe extern "system" fn wait_frame_event_x(_this: *mut std::ffi::c_void, ty: u32, timeout_ms: u32, block: *const u8, flags: u32, token: *mut u64) -> HRESULT {
    // (`UCL_LOOK_STATS=2`: a frame's time on the thread that submits, added up)
    let _cost = super::write_watch_stats::deep().then(|| crate::hle::api_cost::time(crate::hle::api_cost::Call::WaitFrameEvent));
    let _fe_span = super::barrier_stats::title_other_span(super::barrier_stats::TitleOtherPart::WaitFe);
    trace_calls(format_args!("WaitFrameEventX(type {ty}, timeout {timeout_ms} ms, block {block:p}, flags {flags:#x}, token in {:#x})", if token.is_null() { 0 } else { *token }));
    let scheduled = with(|c| {
        ((ty as usize) < TYPES && c.kinds[ty as usize].scheduled)
            .then(|| (c.kinds[ty as usize].internal as usize, (interval_override() == Some(0)).then(|| Arc::clone(&c.kinds[ty as usize].extra))))
    });
    let Some((internal, scheduled_extra)) = scheduled else { return E_INVALIDARG };
    let token_in = if token.is_null() { 0 } else { *token };
    if ty == 0 && token_in != 0 && (!ISSUED.lock().unwrap().iter().any(|e| e.0 == token_in) || flags & TOKEN_ON_TIMEOUT != 0) {
        return E_INVALIDARG;
    }
    let extra = match ancillary(block) {
        Ok(h) => h,
        Err(e) => return e,
    };
    let (hr, index, origin_now) = if let Some(scheduled_extra) = scheduled_extra {
        for &h in &scheduled_extra.0 {
            if SetEvent(h) == 0 {
                ReleaseSemaphore(h, 1, std::ptr::null_mut());
            }
        }
        let (hr, index) = if !extra.is_empty() && (flags & WAIT_ALL) != 0 {
            let r = WaitForMultipleObjects(extra.len() as u32, extra.as_ptr(), 1, timeout_ms);
            ACTIVITY[0].fetch_add(1, Ordering::Relaxed);
            if r == WAIT_TIMEOUT {
                ACTIVITY[1].fetch_add(1, Ordering::Relaxed);
                (S_FALSE, -1)
            } else if ((r - WAIT_OBJECT_0) as usize) < extra.len() {
                (S_OK, -2)
            } else {
                (E_FAIL, -1)
            }
        } else {
            ACTIVITY[0].fetch_add(1, Ordering::Relaxed);
            (S_OK, -2)
        };
        let now = qpc();
        if ty == 0 && hr == S_OK {
            LAST_ORIGIN.store(now, Ordering::Relaxed);
        }
        (hr, index, Some(now))
    } else {
        let mut hs = [std::ptr::null_mut(); 64];
        hs[0] = internal as HANDLE;
        hs[1..1 + extra.len()].copy_from_slice(&extra);
        let count = 1 + extra.len();
        let r = WaitForMultipleObjects(count as u32, hs.as_ptr(), (flags & WAIT_ALL != 0) as i32, timeout_ms);
        ACTIVITY[0].fetch_add(1, Ordering::Relaxed);
        if r == WAIT_TIMEOUT {
            ACTIVITY[1].fetch_add(1, Ordering::Relaxed);
        }
        let (hr, index) = if r == WAIT_TIMEOUT {
            (S_FALSE, -1)
        } else if ((r - WAIT_OBJECT_0) as usize) < count {
            // -2: the frame event itself, else the index of the ancillary handle
            (S_OK, if r == WAIT_OBJECT_0 { -2 } else { (r - WAIT_OBJECT_0) as i32 - 1 })
        } else {
            (E_FAIL, -1)
        };
        (hr, index, None)
    };
    note_signaled(block, index);
    if hr == E_FAIL {
        return hr;
    }
    let issue = index == -2 || (index == -1 && flags & TOKEN_ON_TIMEOUT != 0);
    if ty == 0 && issue {
        // the origin this wait consumed (a timeout with TOKEN_ON_TIMEOUT: now)
        let origin = origin_now
            .or_else(|| if index == -2 { take_origin(&ORIGINS) } else { None })
            .unwrap_or_else(qpc);
        let mut issued = ISSUED.lock().unwrap();
        if token_in != 0 {
            if let Some(e) = issued.iter_mut().find(|e| e.0 == token_in) {
                e.1 = origin;
            }
        } else {
            let mut t = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed) & TOKEN_MASK;
            if t == 0 {
                t = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed) & TOKEN_MASK;
            }
            if issued.len() >= KNOWN_TOKENS {
                issued.pop_front();
            }
            issued.push_back((t, origin));
            if !token.is_null() {
                *token = t;
            }
        }
    }
    hr
}

/// `PresentX` flipped the frame of `token` (without an attached GPU present fence).
pub fn mark_flipped(token: u64) {
    mark_flipped_with_fence(token, None);
}

/// `PresentX` flipped the frame of `token`, optionally attaching the signaled `(ID3D12Fence, value)`
/// of the submitted present copy/compositor command list. Callers MUST pass `None` on skipped or
/// unsignalled paths so `GetFrameStatisticsX` never stalls on an unsignalled fence.
pub fn mark_flipped_with_fence(token: u64, fence: Option<(ID3D12Fence, u64)>) {
    if token == 0 {
        return;
    }
    // the frame's own origin (a token UCL did not issue: the latest origin)
    let origin = ISSUED
        .lock()
        .unwrap()
        .iter()
        .rev()
        .find(|e| e.0 == token)
        .map(|e| e.1)
        .unwrap_or_else(|| LAST_ORIGIN.load(Ordering::Relaxed));
    let now = qpc();
    let evicted = {
        let mut f = FLIPPED.lock().unwrap();
        let present_seq = PRESENT_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        f.record(token, origin, now, present_seq, fence.map(|(f, v)| (SendFence(f), v)))
    };
    drop(evicted);
}

/// device #81 GetFrameStatisticsX(token, type, count in/out, statistics): one record
/// `{ u32 type; …; i64 origin qpc @0x10; i64 flip qpc @0x18 }` once the frame was flipped.
pub unsafe extern "system" fn frame_statistics_x(_this: *mut std::ffi::c_void, token: u64, ty: u32, count: *mut u32, stats: *mut u8) -> HRESULT {
    if count.is_null() || stats.is_null() {
        return E_INVALIDARG;
    }
    let wait_gpu = flip_wait_gpu();
    let (flipped, released_fence, first_incomplete) = {
        let mut table = FLIPPED.lock().unwrap();
        let cur_seq = PRESENT_SEQ.load(Ordering::Relaxed);
        query_flip_stats(&mut table, &FLIP_TELEMETRY, token, cur_seq, wait_gpu, qpc)
    };
    drop(released_fence);
    if let Some((completed, target, age)) = first_incomplete {
        crate::xlog_info!(
            "D3D12.X: frame: GetFrameStatisticsX queried token {token:#x} while present GPU fence incomplete (completed={completed} < value={target}, age={age}, wait_gpu={wait_gpu})"
        );
    }
    ACTIVITY[2].fetch_add(1, Ordering::Relaxed);
    let Some((origin, flip)) = flipped else {
        ACTIVITY[3].fetch_add(1, Ordering::Relaxed);
        *count = 0;
        return E_FAIL;
    };
    if *count < 1 {
        return E_INVALIDARG;
    }
    *count = 1;
    (stats as *mut u32).write_unaligned(ty);
    (stats.add(0x10) as *mut i64).write_unaligned(if origin != 0 && origin <= flip { origin } else { flip });
    (stats.add(0x18) as *mut i64).write_unaligned(flip);
    S_OK
}

/// sleep until `deadline` (qpc); false: woken by a change of the schedule
unsafe fn sleep_until(timer: HANDLE, deadline: i64, allow_spin: bool) -> bool {
    const SPIN_US: i64 = 600;
    loop {
        let left = deadline - qpc();
        if left <= 0 {
            return true;
        }
        let left_us = left * 1_000_000 / qpf();
        if !allow_spin || left_us > SPIN_US {
            let wait_us = if allow_spin { left_us - SPIN_US } else { left_us.max(1) };
            let due = -(wait_us * 10); // relative, 100 ns units
            SetWaitableTimer(timer, &due, 0, None, std::ptr::null(), 0);
            let hs = [timer, wake()];
            if WaitForMultipleObjects(2, hs.as_ptr(), 0, INFINITE) == WAIT_OBJECT_0 + 1 {
                return false;
            }
        } else {
            std::hint::spin_loop();
        }
    }
}

fn clock_thread() {
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
        let mut timer = CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        if timer.is_null() {
            timer = CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), 0, TIMER_ALL_ACCESS);
        }
        let mut last = [i64::MIN / 2; TYPES];
        loop {
            // the next events of the current schedule: every type due at the earliest deadline
            // (types at the same point of the frame fire together – a retail game schedules the
            // origin and type 2 both at offset 0 and waits on type 2; picking one, the origin
            // always won and type 2 never came)
            let plan = with(|c| {
                let effective_us = if c.active { effective_clock_interval_us(c.interval_us, interval_override()) } else { None }?;
                let interval = ticks(effective_us as i64);
                let now = qpc();
                let due: Vec<(i64, usize, usize, Arc<Handles>)> = c
                    .kinds
                    .iter()
                    .enumerate()
                    .filter(|(_, k)| k.scheduled)
                    .map(|(i, k)| {
                        let offset_us = k.offset_us % effective_us.max(1);
                        let mut d = next_deadline(c.base_qpc, interval, ticks(offset_us as i64), now - 1);
                        if d - last[i] < interval / 2 {
                            d += interval; // this point of the frame already fired
                        }
                        (d, i, k.internal as usize, Arc::clone(&k.extra))
                    })
                    .collect();
                let first = due.iter().map(|e| e.0).min()?;
                Some((c.generation, first, effective_us > 2000, due.into_iter().filter(|e| e.0 == first).collect::<Vec<_>>()))
            });
            let Some((generation, deadline, allow_spin, due)) = plan else {
                WaitForMultipleObjects(1, &wake(), 0, INFINITE);
                continue;
            };
            if !sleep_until(timer, deadline, allow_spin) || !with(|c| c.generation == generation) {
                continue;
            }
            for (_, ty, internal, extra) in due {
                last[ty] = deadline;
                if ty == 0 {
                    let now = qpc();
                    LAST_ORIGIN.store(now, Ordering::Relaxed);
                    publish_origin(&ORIGINS, internal as HANDLE, now, || {});
                } else {
                    SetEvent(internal as HANDLE);
                }
                for &h in &extra.0 {
                    if SetEvent(h) == 0 {
                        ReleaseSemaphore(h, 1, std::ptr::null_mut());
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod flip_fence_tests {
    #![cfg(feature = "t-d3d12x-misc")]
    use super::*;

    #[derive(Clone)]
    struct MockFence(Arc<AtomicU64>);

    impl MockFence {
        fn new(initial: u64) -> Self {
            Self(Arc::new(AtomicU64::new(initial)))
        }

        fn set(&self, v: u64) {
            self.0.store(v, Ordering::Release);
        }
    }

    impl FlipFence for MockFence {
        fn completed_value(&self) -> u64 {
            self.0.load(Ordering::Acquire)
        }
    }

    #[test]
    fn parse_flip_wait_gpu_defaults_off_and_accepts_explicit_enable() {
        assert!(!parse_flip_wait_gpu(None));
        assert!(!parse_flip_wait_gpu(Some("")));
        assert!(!parse_flip_wait_gpu(Some("0")));
        assert!(!parse_flip_wait_gpu(Some("false")));
        assert!(!parse_flip_wait_gpu(Some("OFF")));
        assert!(!parse_flip_wait_gpu(Some("2")));
        assert!(parse_flip_wait_gpu(Some("1")));
        assert!(parse_flip_wait_gpu(Some(" 1 ")));
        assert!(parse_flip_wait_gpu(Some("true")));
        assert!(parse_flip_wait_gpu(Some("ON")));
    }

    #[test]
    fn incomplete_fence_counts_hits_with_wait_gpu_off_and_gates_until_complete_when_on() {
        // Default OFF (`UCL_FLIP_WAIT_GPU=0`): incomplete fence increments `incomplete_fence_hits`
        // while still reporting `S_OK` (preserving submitted_qpc) until completion.
        let mut table = FlipTable::new();
        let telem = FlipTelemetry::new();
        let fence = MockFence::new(3);
        table.record(10, 100, 150, 1, Some((fence.clone(), 5)));

        let (res1, rel1, first1) = query_flip_stats(&mut table, &telem, 10, 1, false, || 999);
        assert_eq!(res1, Some((100, 150)));
        assert!(rel1.is_none());
        assert_eq!(first1, Some((3, 5, 0)));
        assert_eq!(telem.snapshot(), (1, [1, 0, 0, 0, 0]));

        let (res2, rel2, first2) = query_flip_stats(&mut table, &telem, 10, 1, false, || 999);
        assert_eq!(res2, Some((100, 150)));
        assert!(rel2.is_none());
        assert_eq!(first2, None, "1-shot incomplete log triggers only on first hit");
        assert_eq!(telem.snapshot(), (2, [2, 0, 0, 0, 0]));

        fence.set(5);
        let (res3, rel3, first3) = query_flip_stats(&mut table, &telem, 10, 1, false, || 999);
        assert_eq!(res3, Some((100, 150)));
        assert!(rel3.is_some(), "completed fence must be released");
        assert_eq!(first3, None);
        assert_eq!(telem.snapshot(), (2, [3, 0, 0, 0, 0]));

        // Opt-in ON (`UCL_FLIP_WAIT_GPU=1`): returns `None` (`E_FAIL`) while incomplete,
        // incrementing `incomplete_fence_hits`, and latches `flip_qpc` once `completed >= value`.
        let mut wait_table = FlipTable::new();
        let wait_telem = FlipTelemetry::new();
        let wait_fence = MockFence::new(4);
        wait_table.record(20, 200, 250, 2, Some((wait_fence.clone(), 5)));

        let (p1, pre1, pfirst1) = query_flip_stats(&mut wait_table, &wait_telem, 20, 2, true, || 300);
        assert_eq!(p1, None);
        assert!(pre1.is_none());
        assert_eq!(pfirst1, Some((4, 5, 0)));
        assert_eq!(wait_telem.snapshot(), (1, [1, 0, 0, 0, 0]));

        let (p2, pre2, pfirst2) = query_flip_stats(&mut wait_table, &wait_telem, 20, 2, true, || 310);
        assert_eq!(p2, None);
        assert!(pre2.is_none());
        assert_eq!(pfirst2, None);
        assert_eq!(wait_telem.snapshot(), (2, [2, 0, 0, 0, 0]));

        wait_fence.set(5);
        let (ok1, rel_ok1, ok_first1) = query_flip_stats(&mut wait_table, &wait_telem, 20, 2, true, || 320);
        assert_eq!(ok1, Some((200, 320)));
        assert!(rel_ok1.is_some());
        assert_eq!(ok_first1, None);
        assert_eq!(wait_telem.snapshot(), (2, [3, 0, 0, 0, 0]));

        // Subsequent query keeps the latched `flip_qpc = 320` rather than re-reading QPC.
        let (ok2, rel_ok2, ok_first2) = query_flip_stats(&mut wait_table, &wait_telem, 20, 2, true, || 888);
        assert_eq!(ok2, Some((200, 320)));
        assert!(rel_ok2.is_none());
        assert_eq!(ok_first2, None);
        assert_eq!(wait_telem.snapshot(), (2, [4, 0, 0, 0, 0]));
    }

    #[test]
    fn device_removed_u64_max_never_stalls_flip_wait_gpu() {
        let mut table = FlipTable::new();
        let telem = FlipTelemetry::new();
        let removed_fence = MockFence::new(u64::MAX);
        table.record(30, 300, 350, 1, Some((removed_fence, 10)));

        let (res, rel, first) = query_flip_stats(&mut table, &telem, 30, 1, true, || 410);
        assert_eq!(res, Some((300, 410)));
        assert!(rel.is_some(), "DeviceRemoved fence must be treated as complete and released");
        assert_eq!(first, None);
        assert_eq!(telem.snapshot(), (0, [1, 0, 0, 0, 0]));
    }

    #[test]
    fn skipped_none_fence_never_stalls_and_never_increments_incomplete_hits() {
        let mut table: FlipTable<MockFence> = FlipTable::new();
        let telem = FlipTelemetry::new();
        table.record(40, 400, 450, 1, None);

        let (off_res, off_rel, off_first) = query_flip_stats(&mut table, &telem, 40, 1, false, || 500);
        assert_eq!(off_res, Some((400, 450)));
        assert!(off_rel.is_none());
        assert_eq!(off_first, None);

        let (on_res, on_rel, on_first) = query_flip_stats(&mut table, &telem, 40, 1, true, || 600);
        assert_eq!(on_res, Some((400, 450)));
        assert!(on_rel.is_none());
        assert_eq!(on_first, None);
        assert_eq!(telem.snapshot(), (0, [2, 0, 0, 0, 0]));
    }

    #[test]
    fn queried_token_age_histogram_records_exact_buckets_0_to_4_plus() {
        let mut table: FlipTable<MockFence> = FlipTable::new();
        let telem = FlipTelemetry::new();
        for seq in 1..=7u64 {
            table.record(100 + seq, seq as i64 * 10, seq as i64 * 10 + 5, seq, None);
        }
        let cur_seq = 7;
        // age 0 (token 107) x 1
        assert!(query_flip_stats(&mut table, &telem, 107, cur_seq, false, || 0).0.is_some());
        // age 1 (token 106) x 2
        assert!(query_flip_stats(&mut table, &telem, 106, cur_seq, false, || 0).0.is_some());
        assert!(query_flip_stats(&mut table, &telem, 106, cur_seq, false, || 0).0.is_some());
        // age 2 (token 105) x 3
        for _ in 0..3 {
            assert!(query_flip_stats(&mut table, &telem, 105, cur_seq, false, || 0).0.is_some());
        }
        // age 3 (token 104) x 1
        assert!(query_flip_stats(&mut table, &telem, 104, cur_seq, false, || 0).0.is_some());
        // age 4 (token 103) x 1 + age 6 (token 101) x 2 -> 3 total in bucket 4+
        assert!(query_flip_stats(&mut table, &telem, 103, cur_seq, false, || 0).0.is_some());
        assert!(query_flip_stats(&mut table, &telem, 101, cur_seq, false, || 0).0.is_some());
        assert!(query_flip_stats(&mut table, &telem, 101, cur_seq, false, || 0).0.is_some());
        // unknown token must not affect histogram
        assert!(query_flip_stats(&mut table, &telem, 9999, cur_seq, false, || 0).0.is_none());

        assert_eq!(telem.snapshot(), (0, [1, 2, 3, 1, 3]));
    }

    #[test]
    fn mark_flipped_with_none_fence_reports_s_ok_through_frame_statistics_x() {
        const TOK: u64 = 0x7F00_0000_0042;
        mark_flipped_with_fence(TOK, None);
        let (mut n, mut st) = (1u32, [0u8; 0x40]);
        unsafe {
            assert_eq!(frame_statistics_x(std::ptr::null_mut(), TOK, 2, &mut n, st.as_mut_ptr()), S_OK);
            assert_eq!(n, 1);
            let ty = u32::from_le_bytes(st[0..4].try_into().unwrap());
            let origin = i64::from_le_bytes(st[0x10..0x18].try_into().unwrap());
            let flip = i64::from_le_bytes(st[0x18..0x20].try_into().unwrap());
            assert_eq!(ty, 2);
            assert!(flip > 0 && origin <= flip);

            let mut zero = 0u32;
            assert_eq!(frame_statistics_x(std::ptr::null_mut(), TOK, 0, &mut zero, st.as_mut_ptr()), E_INVALIDARG);
        }
    }
}


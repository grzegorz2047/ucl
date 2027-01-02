//! Lock-free per-frame barrier telemetry, coarse CPU phase profile, and opt-in
//! `UCL_SCOPED_BARRIERS=1` switch.
//!
//! Tracks every PC barrier emitted across `#146` enhanced barrier groups, `#26` legacy
//! `ResourceBarrier`, console cache/pipeline flushes, two-pass mesh draws, indirect guard/clamp,
//! split compute chains, castable-alias fixups, and software console lists, plus coarse per-frame
//! submit/present CPU phase timings. Counters use relaxed atomics (<2 ns, zero locks) and report
//! per-frame averages at `PresentX` boundaries when `UCL_BARRIER_STATS=1` or `UCL_ACTIVITY=1`.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Mode for `UCL_SCOPED_BARRIERS`:
/// - `Off` (default / `0`): every `#146` and `#26` UAV barrier emits global `UAV(NULL)`.
/// - `ElideOnly` (`elide_only` / `elide`): keeps every title barrier global `UAV(NULL)` with zero
///   semantic change, dropping only the redundant double `UAV(NULL)` (`146_dbl`) when `#146`
///   already emits a global `UAV(NULL)` alongside texture UAV transitions.
/// - `Full` (`1` / `full`): inspects `#146` groups and scopes known-unaliased texture barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScopedBarriersMode {
    Off,
    ElideOnly,
    Full,
}

pub(super) fn parse_scoped_barriers_mode(v: Option<&str>) -> ScopedBarriersMode {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "full") => ScopedBarriersMode::Full,
        Some("elide_only" | "elide") => ScopedBarriersMode::ElideOnly,
        _ => ScopedBarriersMode::Off,
    }
}

#[cfg(test)]
std::thread_local! {
    static TEST_SCOPED_BARRIERS: std::cell::Cell<Option<ScopedBarriersMode>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct ScopedBarriersGuard(Option<ScopedBarriersMode>);

#[cfg(test)]
impl Drop for ScopedBarriersGuard {
    fn drop(&mut self) {
        TEST_SCOPED_BARRIERS.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(super) fn set_scoped_barriers_for_test(val: bool) -> ScopedBarriersGuard {
    set_scoped_barriers_mode_for_test(if val { ScopedBarriersMode::Full } else { ScopedBarriersMode::Off })
}

#[cfg(test)]
pub(super) fn set_scoped_barriers_mode_for_test(mode: ScopedBarriersMode) -> ScopedBarriersGuard {
    let prev = TEST_SCOPED_BARRIERS.with(|c| c.replace(Some(mode)));
    ScopedBarriersGuard(prev)
}

pub(super) fn scoped_barriers_mode() -> ScopedBarriersMode {
    #[cfg(test)]
    if let Some(v) = TEST_SCOPED_BARRIERS.with(|c| c.get()) {
        return v;
    }
    static MODE: OnceLock<ScopedBarriersMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_scoped_barriers_mode(std::env::var("UCL_SCOPED_BARRIERS").ok().as_deref());
        match mode {
            ScopedBarriersMode::Off => {}
            ScopedBarriersMode::ElideOnly => {
                crate::xlog_info!("D3D12.X: UCL_SCOPED_BARRIERS=elide_only – eliding redundant double UAV(NULL) in #146 while keeping all title barriers global");
            }
            ScopedBarriersMode::Full => {
                crate::xlog_info!("D3D12.X: UCL_SCOPED_BARRIERS=1 – inspecting #146 groups and scoping known-unaliased texture barriers");
            }
        }
        mode
    })
}

/// True iff full `UCL_SCOPED_BARRIERS=1` texture scoping is active.
pub(super) fn scoped_barriers_enabled() -> bool {
    scoped_barriers_mode() == ScopedBarriersMode::Full
}

/// Parse `UCL_COPY_BARRIERS` (default ON; `"0"`, `"false"`, or `"off"` disables).
pub(super) fn parse_copy_barriers(v: Option<&str>) -> bool {
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off")
    )
}

#[cfg(test)]
std::thread_local! {
    static TEST_COPY_BARRIERS: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(super) struct CopyBarriersGuard(Option<bool>);

#[cfg(test)]
impl Drop for CopyBarriersGuard {
    fn drop(&mut self) {
        TEST_COPY_BARRIERS.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(super) fn set_copy_barriers_for_test(val: Option<bool>) -> CopyBarriersGuard {
    let prev = TEST_COPY_BARRIERS.with(|c| c.replace(val));
    CopyBarriersGuard(prev)
}

/// Whether legacy `#146` mode emits real copy/indirect-covering barriers instead of eliding them
/// after a prior legacy `UAV(NULL)` (`UCL_COPY_BARRIERS`, default ON; `"0"`, `"false"`, or `"off"`
/// disables and restores the old elision behaviour).
pub(super) fn copy_barriers_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_COPY_BARRIERS.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_copy_barriers(std::env::var("UCL_COPY_BARRIERS").ok().as_deref());
        if on {
            crate::xlog_info!("D3D12.X: UCL_COPY_BARRIERS=1 (default on) – emitting real copy/indirect barriers in legacy #146 mode instead of eliding after UAV(NULL)");
        } else {
            crate::xlog_info!("D3D12.X: UCL_COPY_BARRIERS=0 – disabled; keeping legacy #146 UAV(NULL) elision behaviour");
        }
        on
    })
}

/// Parse `UCL_ELIDE_CLEAN_UAV_BARRIERS` (default ON; `"0"`, `"false"`, or `"off"` disables).
pub(super) fn parse_elide_clean_uav_barriers(v: Option<&str>) -> bool {
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off")
    )
}

#[cfg(test)]
std::thread_local! {
    static TEST_ELIDE_CLEAN_UAV_BARRIERS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct ElideCleanUavBarriersGuard(Option<bool>);

#[cfg(test)]
impl Drop for ElideCleanUavBarriersGuard {
    fn drop(&mut self) {
        TEST_ELIDE_CLEAN_UAV_BARRIERS.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(super) fn set_elide_clean_uav_barriers_for_test(val: bool) -> ElideCleanUavBarriersGuard {
    let prev = TEST_ELIDE_CLEAN_UAV_BARRIERS.with(|c| c.replace(Some(val)));
    ElideCleanUavBarriersGuard(prev)
}

/// Whether repeat global `UAV(NULL)` barriers on a command list with no intervening GPU work
/// since its previous global `UAV(NULL)` barrier are elided (`UCL_ELIDE_CLEAN_UAV_BARRIERS`,
/// default ON; `"0"` disables). A fresh/reset/split list always starts dirty (fail-closed) so
/// its first `UAV(NULL)` is never elided.
pub(super) fn elide_clean_uav_barriers_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_ELIDE_CLEAN_UAV_BARRIERS.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_elide_clean_uav_barriers(
            std::env::var("UCL_ELIDE_CLEAN_UAV_BARRIERS").ok().as_deref(),
        );
        if !on {
            crate::xlog_info!("D3D12.X: UCL_ELIDE_CLEAN_UAV_BARRIERS=0 – keeping repeat global UAV(NULL) barriers on clean command lists");
        }
        on
    })
}

/// Whether UCL's own internal indirect-argument barriers (`indirect_guard`, `clamp`, and
/// `make_scaled_args_buffer`) scope their `UAV` barrier to the specific UMA memory window /
/// buffer resource(s) they read instead of emitting a global `UAV(NULL)`
/// (`UCL_SCOPED_INDIRECT_BARRIERS=1`, default off until proven on PC runs).
pub(super) fn scoped_indirect_barriers_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("UCL_SCOPED_INDIRECT_BARRIERS").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::xlog_info!("D3D12.X: UCL_SCOPED_INDIRECT_BARRIERS=1 – scoping unaliased indirect guard/clamp/scale UAV barriers");
        }
        on
    })
}

pub(super) fn parse_scoped_batch_indirect_barriers(v: Option<&str>) -> bool {
    v.is_some_and(|s| s.trim() == "1")
}

#[cfg(test)]
std::thread_local! {
    static TEST_SCOPED_BATCH_INDIRECT_BARRIERS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct ScopedBatchIndirectBarriersGuard(Option<bool>);

#[cfg(test)]
impl Drop for ScopedBatchIndirectBarriersGuard {
    fn drop(&mut self) {
        TEST_SCOPED_BATCH_INDIRECT_BARRIERS.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(super) fn set_scoped_batch_indirect_barriers_for_test(val: bool) -> ScopedBatchIndirectBarriersGuard {
    let prev = TEST_SCOPED_BATCH_INDIRECT_BARRIERS.with(|c| c.replace(Some(val)));
    ScopedBatchIndirectBarriersGuard(prev)
}

/// Whether deferred batched two-pass `ExecuteIndirect` runs (`bind::deferred_commands`) scope
/// Barrier 1 (pre-rewrite / pre-batch) to deduplicated UMA windows, unique UAV console buffers,
/// and `records` (when `open`). Controlled independently by
/// `UCL_SCOPED_BATCH_INDIRECT_BARRIERS=1` (default off) so existing
/// `UCL_SCOPED_INDIRECT_BARRIERS=1` runs stay 100% unchanged for clean A/B comparison.
pub(super) fn scoped_batch_indirect_barriers_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_SCOPED_BATCH_INDIRECT_BARRIERS.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_scoped_batch_indirect_barriers(
            std::env::var("UCL_SCOPED_BATCH_INDIRECT_BARRIERS").ok().as_deref(),
        );
        if on {
            crate::xlog_info!("D3D12.X: UCL_SCOPED_BATCH_INDIRECT_BARRIERS=1 – scoping batched two-pass ExecuteIndirect pre-rewrite UAV barriers");
        }
        on
    })
}

#[cfg(test)]
std::thread_local! {
    static TEST_LOGGING_ENABLED: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
struct LoggingEnabledGuard(Option<bool>);

#[cfg(test)]
impl Drop for LoggingEnabledGuard {
    fn drop(&mut self) {
        TEST_LOGGING_ENABLED.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
fn set_logging_enabled_for_test(val: bool) -> LoggingEnabledGuard {
    let prev = TEST_LOGGING_ENABLED.with(|c| c.replace(Some(val)));
    LoggingEnabledGuard(prev)
}

fn logging_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_LOGGING_ENABLED.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("UCL_BARRIER_STATS").is_ok_and(|v| v.trim() != "0")
            || std::env::var("UCL_ACTIVITY").is_ok_and(|v| v.trim() != "0")
    })
}

#[derive(Clone, Copy)]
pub(super) enum UavNullOrigin {
    Slot146,
    FlushRange,
    FlushPipe,
    LegacyUav,
    LegacyUavTrans,
    ScaledArgs,
    GuardClamp,
    CastableFixup,
    ConsoleList,
}

static UAV_NULL_SLOT146: AtomicU64 = AtomicU64::new(0);
static UAV_NULL_FLUSH_RANGE: AtomicU64 = AtomicU64::new(0);
static UAV_NULL_FLUSH_PIPE: AtomicU64 = AtomicU64::new(0);
static UAV_NULL_LEGACY_UAV: AtomicU64 = AtomicU64::new(0);
static UAV_NULL_LEGACY_UAV_TRANS: AtomicU64 = AtomicU64::new(0);
static UAV_NULL_SCALED_ARGS: AtomicU64 = AtomicU64::new(0);
static UAV_NULL_GUARD_CLAMP: AtomicU64 = AtomicU64::new(0);
static UAV_NULL_SPLIT_CHAIN: AtomicU64 = AtomicU64::new(0);
static UAV_NULL_CASTABLE_FIXUP: AtomicU64 = AtomicU64::new(0);
static UAV_NULL_CONSOLE_LIST: AtomicU64 = AtomicU64::new(0);

static UAV_SCOPED_TITLE: AtomicU64 = AtomicU64::new(0);
static UAV_SCOPED_TEX_ALIAS: AtomicU64 = AtomicU64::new(0);
static UAV_SCOPED_TWO_PASS: AtomicU64 = AtomicU64::new(0);
static UAV_SCOPED_FALLBACK_ALIASED: AtomicU64 = AtomicU64::new(0);
static TRANS_EMITTED: AtomicU64 = AtomicU64::new(0);
static ALIASING_EMITTED: AtomicU64 = AtomicU64::new(0);
static PC_BARRIER_CALLS: AtomicU64 = AtomicU64::new(0);

static SLOT146_TEX_ONLY_NO_UAV: AtomicU64 = AtomicU64::new(0);
static SLOT146_DOUBLE_UAV_NULL: AtomicU64 = AtomicU64::new(0);
static LEGACY_UAV_TRANS_TEX_ONLY: AtomicU64 = AtomicU64::new(0);
static UAV_NULL_ELIDED_SCOPED: AtomicU64 = AtomicU64::new(0);
static UAV_NULL_ELIDED_CLEAN: AtomicU64 = AtomicU64::new(0);
static COPY_BARRIERS_EMITTED: AtomicU64 = AtomicU64::new(0);
static COPY_BARRIERS_WOULD_ELIDE: AtomicU64 = AtomicU64::new(0);
static ENHANCED_GLOBAL: AtomicU64 = AtomicU64::new(0);
static ENHANCED_BUF: AtomicU64 = AtomicU64::new(0);

// Coarse per-frame CPU phase accumulators (microseconds, updated only at submit/present edges).
static CPU_SUBMITS: AtomicU64 = AtomicU64::new(0);
static CPU_SUBMIT_TOTAL_US: AtomicU64 = AtomicU64::new(0);
static CPU_SUBMIT_DEFER_PSO_US: AtomicU64 = AtomicU64::new(0);
static CPU_SUBMIT_REFRESH_US: AtomicU64 = AtomicU64::new(0);
static CPU_SUBMIT_SRV_RW_US: AtomicU64 = AtomicU64::new(0);
static CPU_SUBMIT_PREV_WAIT_US: AtomicU64 = AtomicU64::new(0);
static CPU_SUBMIT_EXEC_US: AtomicU64 = AtomicU64::new(0);
static CPU_PRESENT_US: AtomicU64 = AtomicU64::new(0);
const PRESENT_PARTS: usize = 10;
static PRESENT_US: [AtomicU64; PRESENT_PARTS] = [const { AtomicU64::new(0) }; PRESENT_PARTS];

/// Coarse `title_other` and worker (`rec`) sub-phase buckets (nanosecond accumulators, zero locks,
/// zero allocations). Split by `PRESENT_TID` (the thread calling `PresentX`) vs all other threads.
pub(crate) const TITLE_OTHER_PARTS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum TitleOtherPart {
    WaitFe = 0,
    Fence = 1,
    Phys = 2,
    DefDraw = 3,
}

pub(super) mod page_gap;

static PRESENT_TID: AtomicU32 = AtomicU32::new(0);
static PRESENT_EPOCH: AtomicU64 = AtomicU64::new(0);
static GAP_WALL_US: AtomicU64 = AtomicU64::new(0);
static GAP_CPU_100NS: AtomicU64 = AtomicU64::new(0);
static GAP_SAMPLES: AtomicU64 = AtomicU64::new(0);
static TITLE_OTHER_NS: [AtomicU64; TITLE_OTHER_PARTS] = [const { AtomicU64::new(0) }; TITLE_OTHER_PARTS];
static REC_OTHER_NS: [AtomicU64; TITLE_OTHER_PARTS] = [const { AtomicU64::new(0) }; TITLE_OTHER_PARTS];

#[inline]
fn current_tid() -> u32 {
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// Record the current thread as the `PresentX`-owning thread (check-before-store so steady-state
/// frames perform zero atomic writes).
#[inline]
pub(crate) fn note_present_thread() {
    let tid = current_tid();
    if PRESENT_TID.load(Ordering::Relaxed) != tid {
        PRESENT_EPOCH.fetch_add(1, Ordering::Relaxed);
        PRESENT_TID.store(tid, Ordering::Relaxed);
    }
}

#[inline]
fn is_present_thread() -> bool {
    let ptid = PRESENT_TID.load(Ordering::Relaxed);
    ptid != 0 && ptid == current_tid()
}

/// RAII nanosecond span for high-value boundaries outside `Submit`/`Present` (`WaitFrameEventX`,
/// title fence queries/waits, `MapTitlePhysicalPages`, deferred-draw flushes / two-pass buffer
/// creation). Returns `None` when telemetry is off, inside an active `Submit`/`Present` span, or
/// nested inside an outer `TitleOtherSpan` on the same thread (preventing double-counting).
pub(crate) struct TitleOtherSpan {
    part: TitleOtherPart,
    start: Instant,
}

#[inline]
pub(crate) fn title_other_span(part: TitleOtherPart) -> Option<TitleOtherSpan> {
    if !logging_enabled() {
        return None;
    }
    let enter = IN_CPU_SPAN_DEPTH.with(|d| d.get() == 0)
        && IN_TITLE_OTHER_PART.with(|in_part| {
            if in_part.get() {
                false
            } else {
                in_part.set(true);
                true
            }
        });
    if !enter {
        return None;
    }
    Some(TitleOtherSpan { part, start: Instant::now() })
}

impl Drop for TitleOtherSpan {
    #[inline]
    fn drop(&mut self) {
        IN_TITLE_OTHER_PART.with(|in_part| in_part.set(false));
        let ns = u64::try_from(self.start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if is_present_thread() {
            TITLE_OTHER_NS[self.part as usize].fetch_add(ns, Ordering::Relaxed);
        } else {
            REC_OTHER_NS[self.part as usize].fetch_add(ns, Ordering::Relaxed);
        }
    }
}

fn title_other_suffix(
    title_other_ms: f64,
    parts_ns: [u64; TITLE_OTHER_PARTS],
    frames: u64,
    always: bool,
) -> String {
    if frames == 0 {
        return String::new();
    }
    let accounted_ns = parts_ns.iter().copied().fold(0u64, u64::saturating_add);
    if !always && accounted_ns == 0 {
        return String::new();
    }
    let ms = |ns: u64| ns as f64 / (1_000_000.0 * frames as f64);
    let [wait_fe, fence, phys, def_draw] = parts_ns.map(ms);
    let other = (title_other_ms - wait_fe - fence - phys - def_draw).max(0.0);
    format!(
        " | title_other_parts_ms(wait_fe={wait_fe:.2} fence={fence:.2} phys={phys:.2} def_draw={def_draw:.2} other={other:.2})"
    )
}

fn rec_parts_suffix(parts_ns: [u64; TITLE_OTHER_PARTS], frames: u64, always: bool) -> String {
    if frames == 0 {
        return String::new();
    }
    let fence_ns = parts_ns[TitleOtherPart::Fence as usize];
    let phys_ns = parts_ns[TitleOtherPart::Phys as usize];
    let def_draw_ns = parts_ns[TitleOtherPart::DefDraw as usize];
    let accounted_ns = fence_ns.saturating_add(phys_ns).saturating_add(def_draw_ns);
    if !always && accounted_ns == 0 {
        return String::new();
    }
    let ms = |ns: u64| ns as f64 / (1_000_000.0 * frames as f64);
    let (fence, phys, def_draw) = (ms(fence_ns), ms(phys_ns), ms(def_draw_ns));
    format!(" | rec_parts_ms(fence={fence:.2} phys={phys:.2} def_draw={def_draw:.2})")
}

#[derive(Clone, Copy)]
pub(super) enum PresentPart {
    Gate, Deferred, CopyFence, Record, Queue, Swap, DumpFence, DumpCpu, Srv, Bvh,
}

/// Disjoint scopes inside serialized PresentX after on_present sampled the previous frame.
/// The fallback presenter and work on the deferred flusher are outside CPU_PRESENT_US.
pub(super) struct PresentTimer {
    part: PresentPart,
    start: Instant,
    child_us: u64,
}

fn present_children() -> Option<u64> {
    ACTIVE_CPU_SPANS.with(|s| {
        s.borrow().last().filter(|a| a.kind == CpuSpanKind::Present).map(|a| a.nested_child_us)
    })
}

#[inline]
pub(super) fn present_part(is_frame: bool, part: PresentPart) -> Option<PresentTimer> {
    if !is_frame || !logging_enabled() {
        return None;
    }
    Some(PresentTimer { part, child_us: present_children()?, start: Instant::now() })
}

impl PresentTimer {
    fn exclusive(&self, elapsed_us: u64) -> u64 {
        let nested = present_children().unwrap_or(self.child_us).saturating_sub(self.child_us);
        elapsed_us.saturating_sub(nested)
    }
}

impl Drop for PresentTimer {
    fn drop(&mut self) {
        let us = self.exclusive(to_us(self.start.elapsed()));
        PRESENT_US[self.part as usize].fetch_add(us, Ordering::Relaxed);
    }
}

fn present_suffix(total_us: u64, parts: [u64; PRESENT_PARTS], frames: u64) -> String {
    let accounted = parts.iter().copied().fold(0u64, u64::saturating_add);
    if accounted == 0 || frames == 0 {
        return String::new();
    }
    let ms = |us: u64| us as f64 / (1000.0 * frames as f64);
    let [gate, deferred, copy, record, queue, swap, dump_wait, dump_cpu, srv, bvh] = parts.map(ms);
    let other = ms(total_us.saturating_sub(accounted));
    format!(
        " | pres_parts_ms(gate={gate:.2} deferred={deferred:.2} copy_fence={copy:.2} record={record:.2} queue={queue:.2} swap={swap:.2} dump_fence={dump_wait:.2} dump_cpu={dump_cpu:.2} srv={srv:.2} bvh={bvh:.2} other={other:.2})"
    )
}
static CPU_PRESENT_REENTRY_COUNT: AtomicU64 = AtomicU64::new(0);
static CPU_PRESENT_REENTRY_US: AtomicU64 = AtomicU64::new(0);

#[inline]
fn to_us(d: Duration) -> u64 {
    u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}

#[inline]
pub(super) fn note_uav_null(origin: UavNullOrigin) {
    let c = match origin {
        UavNullOrigin::Slot146 => &UAV_NULL_SLOT146,
        UavNullOrigin::FlushRange => &UAV_NULL_FLUSH_RANGE,
        UavNullOrigin::FlushPipe => &UAV_NULL_FLUSH_PIPE,
        UavNullOrigin::LegacyUav => &UAV_NULL_LEGACY_UAV,
        UavNullOrigin::LegacyUavTrans => &UAV_NULL_LEGACY_UAV_TRANS,
        UavNullOrigin::ScaledArgs => &UAV_NULL_SCALED_ARGS,
        UavNullOrigin::GuardClamp => &UAV_NULL_GUARD_CLAMP,
        UavNullOrigin::CastableFixup => &UAV_NULL_CASTABLE_FIXUP,
        UavNullOrigin::ConsoleList => &UAV_NULL_CONSOLE_LIST,
    };
    c.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_uav_null_split_chain() {
    UAV_NULL_SPLIT_CHAIN.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(super) fn note_uav_scoped_title(n: u64) {
    if n > 0 {
        UAV_SCOPED_TITLE.fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub(super) fn note_uav_scoped_tex_alias(n: u64) {
    if n > 0 {
        UAV_SCOPED_TEX_ALIAS.fetch_add(n, Ordering::Relaxed);
    }
}

#[cfg(test)]
pub(super) fn uav_scoped_tex_alias_total() -> u64 {
    UAV_SCOPED_TEX_ALIAS.load(Ordering::Relaxed)
}

/// Cumulative barrier counts for `Close()` failure diagnostics (`enh_global`, `enh_buf`,
/// `sc_tex_alias`, `sc_fb_alias`) so early failures before the first `PresentX` summary still
/// report which barrier paths executed.
pub(super) fn close_failure_counts() -> (u64, u64, u64, u64) {
    (
        ENHANCED_GLOBAL.load(Ordering::Relaxed),
        ENHANCED_BUF.load(Ordering::Relaxed),
        UAV_SCOPED_TEX_ALIAS.load(Ordering::Relaxed),
        UAV_SCOPED_FALLBACK_ALIASED.load(Ordering::Relaxed),
    )
}

#[inline]
pub(super) fn note_uav_scoped_two_pass() {
    UAV_SCOPED_TWO_PASS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(super) fn note_uav_scoped_fallback_aliased(n: u64) {
    if n > 0 {
        UAV_SCOPED_FALLBACK_ALIASED.fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub(super) fn note_pc_barrier_batch(trans: u64, aliasing: u64) {
    PC_BARRIER_CALLS.fetch_add(1, Ordering::Relaxed);
    if trans > 0 {
        TRANS_EMITTED.fetch_add(trans, Ordering::Relaxed);
    }
    if aliasing > 0 {
        ALIASING_EMITTED.fetch_add(aliasing, Ordering::Relaxed);
    }
}

#[inline]
pub(super) fn note_slot146_tex_only_no_uav() {
    SLOT146_TEX_ONLY_NO_UAV.fetch_add(1, Ordering::Relaxed);
}

#[cfg(test)]
std::thread_local! {
    static THREAD_SLOT146_DOUBLE_UAV_NULL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
pub(super) fn note_slot146_double_uav_null() {
    SLOT146_DOUBLE_UAV_NULL.fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    THREAD_SLOT146_DOUBLE_UAV_NULL.with(|c| c.set(c.get().wrapping_add(1)));
}

#[cfg(test)]
pub(super) fn slot146_double_uav_null_thread_total() -> u64 {
    THREAD_SLOT146_DOUBLE_UAV_NULL.with(|c| c.get())
}

#[inline]
pub(super) fn note_legacy_uav_trans_tex_only() {
    LEGACY_UAV_TRANS_TEX_ONLY.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(super) fn note_uav_null_elided_scoped(n: u64) {
    if n > 0 {
        UAV_NULL_ELIDED_SCOPED.fetch_add(n, Ordering::Relaxed);
    }
}

#[cfg(test)]
std::thread_local! {
    static THREAD_UAV_NULL_ELIDED_CLEAN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
pub(super) fn note_uav_null_elided_clean(n: u64) {
    if n > 0 {
        UAV_NULL_ELIDED_CLEAN.fetch_add(n, Ordering::Relaxed);
        #[cfg(test)]
        THREAD_UAV_NULL_ELIDED_CLEAN.with(|c| c.set(c.get().wrapping_add(n)));
    }
}

#[cfg(test)]
pub(super) fn uav_null_elided_clean_total() -> u64 {
    UAV_NULL_ELIDED_CLEAN.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(super) fn uav_null_elided_clean_thread_total() -> u64 {
    THREAD_UAV_NULL_ELIDED_CLEAN.with(|c| c.get())
}

#[cfg(test)]
std::thread_local! {
    static THREAD_COPY_BARRIERS_EMITTED: Cell<u64> = const { Cell::new(0) };
    static THREAD_COPY_BARRIERS_WOULD_ELIDE: Cell<u64> = const { Cell::new(0) };
}

#[inline]
pub(super) fn note_copy_barrier_emitted() {
    COPY_BARRIERS_EMITTED.fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    THREAD_COPY_BARRIERS_EMITTED.with(|c| c.set(c.get().wrapping_add(1)));
}

#[inline]
pub(super) fn note_copy_barrier_would_elide() {
    COPY_BARRIERS_WOULD_ELIDE.fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    THREAD_COPY_BARRIERS_WOULD_ELIDE.with(|c| c.set(c.get().wrapping_add(1)));
}

#[cfg(test)]
pub(super) fn copy_barriers_thread_totals() -> (u64, u64) {
    (
        THREAD_COPY_BARRIERS_EMITTED.with(|c| c.get()),
        THREAD_COPY_BARRIERS_WOULD_ELIDE.with(|c| c.get()),
    )
}

#[inline]
pub(crate) fn note_enhanced_global(n: u64) {
    if n > 0 {
        ENHANCED_GLOBAL.fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn note_enhanced_buf(n: u64) {
    if n > 0 {
        ENHANCED_BUF.fetch_add(n, Ordering::Relaxed);
    }
}

#[cfg(test)]
pub(crate) fn enhanced_counts_total() -> (u64, u64) {
    (
        ENHANCED_GLOBAL.load(Ordering::Relaxed),
        ENHANCED_BUF.load(Ordering::Relaxed),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CpuSpanKind {
    Present,
    Submit,
}

#[derive(Clone, Copy, Debug)]
struct ActiveCpuSpan {
    kind: CpuSpanKind,
    nested_child_us: u64,
}

// Gaps between outermost Submit/Present calls on the Present thread alone.
// Worker submits can overlap those gaps, so this is not additive to title_other.
#[derive(Clone, Copy)]
struct GapEdge {
    epoch: u64,
    wall: Instant,
    cpu_100ns: u64,
}

impl GapEdge {
    fn sample() -> Option<Self> {
        let epoch = PRESENT_EPOCH.load(Ordering::Relaxed);
        if !is_present_thread() {
            return None;
        }
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThread() };
        let cpu_100ns = super::real::thread_cpu_time_100ns(thread)?;
        Some(Self { epoch, wall: Instant::now(), cpu_100ns })
    }

    fn since(self, start: Self) -> Option<(u64, u64)> {
        if self.epoch != start.epoch {
            return None;
        }
        let wall = self.wall.checked_duration_since(start.wall)?;
        Some((to_us(wall), self.cpu_100ns.checked_sub(start.cpu_100ns)?))
    }
}

fn end_present_thread_gap() {
    let Some(start) = GAP_START.with(Cell::take) else { return };
    let page_cost = page_gap::take();
    if let Some((wall, cpu)) = GapEdge::sample().and_then(|end| end.since(start)) {
        GAP_WALL_US.fetch_add(wall, Ordering::Relaxed);
        GAP_CPU_100NS.fetch_add(cpu, Ordering::Relaxed);
        GAP_SAMPLES.fetch_add(1, Ordering::Relaxed);
        if let Some(line) = page_cost.and_then(|w| w.line(wall)) {
            crate::xlog_info!("D3D12.X: {line}");
        }
    }
}

fn gap_suffix(d: &Snap, frames: u64) -> String {
    if d.gap_samples == 0 || frames == 0 {
        return String::new();
    }
    // GetThreadTimes can advance a whole clock tick during one short gap.
    // Clamp only after summing the window. Off-CPU includes preemption.
    let wall = d.gap_wall_us as f64 / (1000.0 * frames as f64);
    let cpu = (d.gap_cpu_100ns as f64 / (10000.0 * frames as f64)).min(wall);
    format!(" | present_thread_gap_ms(wall={wall:.2} cpu={cpu:.2} off_cpu={:.2} samples={})", wall - cpu, d.gap_samples)
}

thread_local! {
    static GAP_START: Cell<Option<GapEdge>> = const { Cell::new(None) };
    /// Per-thread stack of active coarse CPU spans (`Present`, `Submit`). When `Present`
    /// re-enters `q_execute_command_lists` on the same thread, the nested `Submit` span's
    /// inclusive duration is subtracted from the enclosing `Present` span so `present + submit +
    /// title_other == wall` without double-counting `prev_wait`/`exec` into `present`.
    static ACTIVE_CPU_SPANS: RefCell<Vec<ActiveCpuSpan>> = const { RefCell::new(Vec::new()) };
    /// Fast scalar mirror of `ACTIVE_CPU_SPANS.len()` so `title_other_span` skips time inside
    /// `Present` or `Submit` without borrowing the `RefCell`.
    static IN_CPU_SPAN_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// True while a `TitleOtherSpan` is active on this thread (prevents nested double-counting).
    static IN_TITLE_OTHER_PART: Cell<bool> = const { Cell::new(false) };
}

pub(super) struct CpuPhaseSpan {
    kind: CpuSpanKind,
    started: Instant,
    active: bool,
}

impl CpuPhaseSpan {
    #[inline]
    fn enter(kind: CpuSpanKind) -> Self {
        if logging_enabled() && IN_CPU_SPAN_DEPTH.with(|d| d.get() == 0) {
            end_present_thread_gap();
        }
        IN_CPU_SPAN_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        ACTIVE_CPU_SPANS.with(|stack| {
            stack.borrow_mut().push(ActiveCpuSpan { kind, nested_child_us: 0 });
        });
        Self { kind, started: Instant::now(), active: true }
    }

    #[inline]
    pub(super) fn started(&self) -> Instant {
        self.started
    }

    #[inline]
    pub(super) fn finish(self) {
        let elapsed = self.started.elapsed();
        let _ = self.finish_with_duration(elapsed);
    }

    fn finish_with_duration(mut self, inclusive: Duration) -> (u64, bool) {
        if !self.active {
            return (0, false);
        }
        self.active = false;
        IN_CPU_SPAN_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        let inclusive_us = to_us(inclusive);
        let (exclusive_us, in_present) = ACTIVE_CPU_SPANS.with(|stack| {
            let mut s = stack.borrow_mut();
            let popped = s.pop();
            debug_assert_eq!(popped.map(|p| p.kind), Some(self.kind));
            let child_us = popped.map_or(0, |p| p.nested_child_us);
            let exclusive_us = inclusive_us.saturating_sub(child_us);
            if let Some(parent) = s.last_mut() {
                parent.nested_child_us = parent.nested_child_us.saturating_add(inclusive_us);
            }
            let in_present = self.kind == CpuSpanKind::Submit
                && s.iter().any(|a| a.kind == CpuSpanKind::Present);
            (exclusive_us, in_present)
        });
        match self.kind {
            CpuSpanKind::Submit => {
                CPU_SUBMITS.fetch_add(1, Ordering::Relaxed);
                CPU_SUBMIT_TOTAL_US.fetch_add(exclusive_us, Ordering::Relaxed);
                if in_present {
                    CPU_PRESENT_REENTRY_COUNT.fetch_add(1, Ordering::Relaxed);
                    CPU_PRESENT_REENTRY_US.fetch_add(exclusive_us, Ordering::Relaxed);
                }
            }
            CpuSpanKind::Present => {
                CPU_PRESENT_US.fetch_add(exclusive_us, Ordering::Relaxed);
            }
        }
        if logging_enabled() && IN_CPU_SPAN_DEPTH.with(|d| d.get() == 0) {
            let start = GapEdge::sample();
            page_gap::begin(start.is_some());
            GAP_START.with(|s| s.set(start));
        }
        (exclusive_us, in_present)
    }
}

impl Drop for CpuPhaseSpan {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            IN_CPU_SPAN_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
            ACTIVE_CPU_SPANS.with(|stack| {
                let mut s = stack.borrow_mut();
                let popped = s.pop();
                debug_assert_eq!(popped.map(|p| p.kind), Some(self.kind));
                if let (Some(child), Some(parent)) = (popped, s.last_mut()) {
                    parent.nested_child_us = parent.nested_child_us.saturating_add(child.nested_child_us);
                }
            });
        }
    }
}

#[inline]
pub(super) fn begin_present_span() -> CpuPhaseSpan {
    note_present_thread();
    CpuPhaseSpan::enter(CpuSpanKind::Present)
}

#[inline]
pub(super) fn begin_submit_span() -> CpuPhaseSpan {
    CpuPhaseSpan::enter(CpuSpanKind::Submit)
}

#[inline]
pub(super) fn note_submit_defer_pso(d: Duration) {
    CPU_SUBMIT_DEFER_PSO_US.fetch_add(to_us(d), Ordering::Relaxed);
}

#[inline]
pub(super) fn note_submit_refresh(d: Duration) {
    CPU_SUBMIT_REFRESH_US.fetch_add(to_us(d), Ordering::Relaxed);
}

#[inline]
pub(super) fn note_submit_srv_rewrite(d: Duration) {
    CPU_SUBMIT_SRV_RW_US.fetch_add(to_us(d), Ordering::Relaxed);
}

#[inline]
pub(super) fn note_submit_prev_wait(d: Duration) {
    CPU_SUBMIT_PREV_WAIT_US.fetch_add(to_us(d), Ordering::Relaxed);
}

#[inline]
pub(super) fn note_submit_exec(d: Duration) {
    CPU_SUBMIT_EXEC_US.fetch_add(to_us(d), Ordering::Relaxed);
}

#[derive(Clone, Copy, Default)]
struct Snap {
    s146: u64,
    flush_r: u64,
    flush_p: u64,
    leg_uav: u64,
    leg_tr: u64,
    scale: u64,
    guard: u64,
    split: u64,
    fixup: u64,
    clist: u64,
    sc_title: u64,
    sc_tex_alias: u64,
    sc_tp: u64,
    sc_fb: u64,
    trans: u64,
    alias: u64,
    pc_calls: u64,
    w_tex_no_uav: u64,
    w_dbl: u64,
    w_leg_tex: u64,
    elided_sc: u64,
    elided_clean: u64,
    copy_emitted: u64,
    copy_would_elide: u64,
    enh_global: u64,
    enh_buf: u64,
    submits: u64,
    sub_tot: u64,
    sub_pso: u64,
    sub_ref: u64,
    ref_lock: u64,
    ref_tex: u64,
    ref_sparse: u64,
    ref_look: u64,
    sub_rw: u64,
    sub_pw: u64,
    sub_ex: u64,
    pres: u64,
    pres_parts: [u64; PRESENT_PARTS],
    title_other_ns: [u64; TITLE_OTHER_PARTS],
    rec_other_ns: [u64; TITLE_OTHER_PARTS],
    gap_wall_us: u64,
    gap_cpu_100ns: u64,
    gap_samples: u64,
    pres_reentry_n: u64,
    pres_reentry_us: u64,
}

impl Snap {
    fn read() -> Self {
        let [ref_lock, ref_tex] = super::submit_cost::refresh_lock_and_textures_us();
        let [ref_look, sp_lock, sp_scan, sp_up] = super::sparse::timing_totals();
        let ref_sparse = sp_lock.saturating_add(sp_scan).saturating_add(sp_up);
        Self {
            s146: UAV_NULL_SLOT146.load(Ordering::Relaxed),
            flush_r: UAV_NULL_FLUSH_RANGE.load(Ordering::Relaxed),
            flush_p: UAV_NULL_FLUSH_PIPE.load(Ordering::Relaxed),
            leg_uav: UAV_NULL_LEGACY_UAV.load(Ordering::Relaxed),
            leg_tr: UAV_NULL_LEGACY_UAV_TRANS.load(Ordering::Relaxed),
            scale: UAV_NULL_SCALED_ARGS.load(Ordering::Relaxed),
            guard: UAV_NULL_GUARD_CLAMP.load(Ordering::Relaxed),
            split: UAV_NULL_SPLIT_CHAIN.load(Ordering::Relaxed),
            fixup: UAV_NULL_CASTABLE_FIXUP.load(Ordering::Relaxed),
            clist: UAV_NULL_CONSOLE_LIST.load(Ordering::Relaxed),
            sc_title: UAV_SCOPED_TITLE.load(Ordering::Relaxed),
            sc_tex_alias: UAV_SCOPED_TEX_ALIAS.load(Ordering::Relaxed),
            sc_tp: UAV_SCOPED_TWO_PASS.load(Ordering::Relaxed),
            sc_fb: UAV_SCOPED_FALLBACK_ALIASED.load(Ordering::Relaxed),
            trans: TRANS_EMITTED.load(Ordering::Relaxed),
            alias: ALIASING_EMITTED.load(Ordering::Relaxed),
            pc_calls: PC_BARRIER_CALLS.load(Ordering::Relaxed),
            w_tex_no_uav: SLOT146_TEX_ONLY_NO_UAV.load(Ordering::Relaxed),
            w_dbl: SLOT146_DOUBLE_UAV_NULL.load(Ordering::Relaxed),
            w_leg_tex: LEGACY_UAV_TRANS_TEX_ONLY.load(Ordering::Relaxed),
            elided_sc: UAV_NULL_ELIDED_SCOPED.load(Ordering::Relaxed),
            elided_clean: UAV_NULL_ELIDED_CLEAN.load(Ordering::Relaxed),
            copy_emitted: COPY_BARRIERS_EMITTED.load(Ordering::Relaxed),
            copy_would_elide: COPY_BARRIERS_WOULD_ELIDE.load(Ordering::Relaxed),
            enh_global: ENHANCED_GLOBAL.load(Ordering::Relaxed),
            enh_buf: ENHANCED_BUF.load(Ordering::Relaxed),
            submits: CPU_SUBMITS.load(Ordering::Relaxed),
            sub_tot: CPU_SUBMIT_TOTAL_US.load(Ordering::Relaxed),
            sub_pso: CPU_SUBMIT_DEFER_PSO_US.load(Ordering::Relaxed),
            sub_ref: CPU_SUBMIT_REFRESH_US.load(Ordering::Relaxed),
            ref_lock,
            ref_tex,
            ref_sparse,
            ref_look,
            sub_rw: CPU_SUBMIT_SRV_RW_US.load(Ordering::Relaxed),
            sub_pw: CPU_SUBMIT_PREV_WAIT_US.load(Ordering::Relaxed),
            sub_ex: CPU_SUBMIT_EXEC_US.load(Ordering::Relaxed),
            pres: CPU_PRESENT_US.load(Ordering::Relaxed),
            pres_parts: std::array::from_fn(|i| PRESENT_US[i].load(Ordering::Relaxed)),
            title_other_ns: std::array::from_fn(|i| TITLE_OTHER_NS[i].load(Ordering::Relaxed)),
            rec_other_ns: std::array::from_fn(|i| REC_OTHER_NS[i].load(Ordering::Relaxed)),
            gap_wall_us: GAP_WALL_US.load(Ordering::Relaxed),
            gap_cpu_100ns: GAP_CPU_100NS.load(Ordering::Relaxed),
            gap_samples: GAP_SAMPLES.load(Ordering::Relaxed),
            pres_reentry_n: CPU_PRESENT_REENTRY_COUNT.load(Ordering::Relaxed),
            pres_reentry_us: CPU_PRESENT_REENTRY_US.load(Ordering::Relaxed),
        }
    }

    fn sub(self, prev: Self) -> Self {
        Self {
            s146: self.s146.saturating_sub(prev.s146),
            flush_r: self.flush_r.saturating_sub(prev.flush_r),
            flush_p: self.flush_p.saturating_sub(prev.flush_p),
            leg_uav: self.leg_uav.saturating_sub(prev.leg_uav),
            leg_tr: self.leg_tr.saturating_sub(prev.leg_tr),
            scale: self.scale.saturating_sub(prev.scale),
            guard: self.guard.saturating_sub(prev.guard),
            split: self.split.saturating_sub(prev.split),
            fixup: self.fixup.saturating_sub(prev.fixup),
            clist: self.clist.saturating_sub(prev.clist),
            sc_title: self.sc_title.saturating_sub(prev.sc_title),
            sc_tex_alias: self.sc_tex_alias.saturating_sub(prev.sc_tex_alias),
            sc_tp: self.sc_tp.saturating_sub(prev.sc_tp),
            sc_fb: self.sc_fb.saturating_sub(prev.sc_fb),
            trans: self.trans.saturating_sub(prev.trans),
            alias: self.alias.saturating_sub(prev.alias),
            pc_calls: self.pc_calls.saturating_sub(prev.pc_calls),
            w_tex_no_uav: self.w_tex_no_uav.saturating_sub(prev.w_tex_no_uav),
            w_dbl: self.w_dbl.saturating_sub(prev.w_dbl),
            w_leg_tex: self.w_leg_tex.saturating_sub(prev.w_leg_tex),
            elided_sc: self.elided_sc.saturating_sub(prev.elided_sc),
            elided_clean: self.elided_clean.saturating_sub(prev.elided_clean),
            copy_emitted: self.copy_emitted.saturating_sub(prev.copy_emitted),
            copy_would_elide: self.copy_would_elide.saturating_sub(prev.copy_would_elide),
            enh_global: self.enh_global.saturating_sub(prev.enh_global),
            enh_buf: self.enh_buf.saturating_sub(prev.enh_buf),
            submits: self.submits.saturating_sub(prev.submits),
            sub_tot: self.sub_tot.saturating_sub(prev.sub_tot),
            sub_pso: self.sub_pso.saturating_sub(prev.sub_pso),
            sub_ref: self.sub_ref.saturating_sub(prev.sub_ref),
            ref_lock: self.ref_lock.saturating_sub(prev.ref_lock),
            ref_tex: self.ref_tex.saturating_sub(prev.ref_tex),
            ref_sparse: self.ref_sparse.saturating_sub(prev.ref_sparse),
            ref_look: self.ref_look.saturating_sub(prev.ref_look),
            sub_rw: self.sub_rw.saturating_sub(prev.sub_rw),
            sub_pw: self.sub_pw.saturating_sub(prev.sub_pw),
            sub_ex: self.sub_ex.saturating_sub(prev.sub_ex),
            pres: self.pres.saturating_sub(prev.pres),
            pres_parts: std::array::from_fn(|i| self.pres_parts[i].saturating_sub(prev.pres_parts[i])),
            title_other_ns: std::array::from_fn(|i| self.title_other_ns[i].saturating_sub(prev.title_other_ns[i])),
            rec_other_ns: std::array::from_fn(|i| self.rec_other_ns[i].saturating_sub(prev.rec_other_ns[i])),
            gap_wall_us: self.gap_wall_us.saturating_sub(prev.gap_wall_us),
            gap_cpu_100ns: self.gap_cpu_100ns.saturating_sub(prev.gap_cpu_100ns),
            gap_samples: self.gap_samples.saturating_sub(prev.gap_samples),
            pres_reentry_n: self.pres_reentry_n.saturating_sub(prev.pres_reentry_n),
            pres_reentry_us: self.pres_reentry_us.saturating_sub(prev.pres_reentry_us),
        }
    }

    fn uav_null_total(self) -> u64 {
        self.s146
            + self.flush_r
            + self.flush_p
            + self.leg_uav
            + self.leg_tr
            + self.scale
            + self.guard
            + self.split
            + self.fixup
            + self.clist
    }
}

/// Single-frame slow-frame threshold (`1000 ms`) for the stall classifier line.
const SLOW_FRAME_WALL_MS: f64 = 1000.0;

/// Classify the dominant contributor to a single slow frame (`wall_ms > SLOW_FRAME_WALL_MS`).
fn classify_slow_frame_dominant(
    defer_pso_ms: f64,
    refresh_ms: f64,
    srv_rw_ms: f64,
    prev_wait_ms: f64,
    exec_ms: f64,
    present_ms: f64,
    other_ms: f64,
) -> &'static str {
    let parts = [
        ("defer_pso", defer_pso_ms),
        ("refresh", refresh_ms),
        ("srv_rw", srv_rw_ms),
        ("prev_wait", prev_wait_ms),
        ("exec", exec_ms),
        ("present", present_ms),
        ("title_other", other_ms),
    ];
    parts
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map_or("unknown", |(name, _)| name)
}

/// Format the per-frame slow-frame diagnostic line, including the `refresh` sub-breakdown
/// (`ref_lock`, `ref_tex`, `ref_sparse`, `ref_look`, `ref_other`) while keeping all top-level
/// `wall=`, `dominant=`, `defer_pso=`, `refresh=`, `srv_rw=`, `prev_wait=`, `exec=`, `present=`,
/// and `title_other=` key-value tokens intact for existing parsers.
fn format_slow_frame_line(frames: u64, wall_ms: f64, fd: Snap) -> String {
    let ms1 = |us: u64| us as f64 / 1000.0;
    let sub_tot = ms1(fd.sub_tot);
    let sub_pso = ms1(fd.sub_pso);
    let sub_ref = ms1(fd.sub_ref);
    let ref_lock = ms1(fd.ref_lock);
    let ref_tex = ms1(fd.ref_tex);
    let ref_sparse = ms1(fd.ref_sparse);
    let ref_look = ms1(fd.ref_look);
    let ref_oth = (sub_ref - ref_lock - ref_tex - ref_sparse - ref_look).max(0.0);
    let sub_rw = ms1(fd.sub_rw);
    let sub_pw = ms1(fd.sub_pw);
    let sub_ex = ms1(fd.sub_ex);
    let sub_oth = (sub_tot - sub_pso - sub_ref - sub_rw - sub_pw - sub_ex).max(0.0);
    let pres_ms = ms1(fd.pres);
    let title_oth = (wall_ms - sub_tot - pres_ms).max(0.0);
    let dom = classify_slow_frame_dominant(sub_pso, sub_ref, sub_rw, sub_pw, sub_ex, pres_ms, title_oth);
    let reentry = if fd.pres_reentry_n > 0 {
        format!(
            " | present_reentry={:.1} ms ({})",
            ms1(fd.pres_reentry_us),
            fd.pres_reentry_n
        )
    } else {
        String::new()
    };
    let reentry = reentry
        + &present_suffix(fd.pres, fd.pres_parts, 1)
        + &title_other_suffix(title_oth, fd.title_other_ns, 1, false)
        + &rec_parts_suffix(fd.rec_other_ns, 1, false)
        + &gap_suffix(&fd, 1);
    format!(
        "D3D12.X: slow frame #{frames} (wall={wall_ms:.1} ms): dominant={dom} (submits={}: defer_pso={sub_pso:.1} refresh={sub_ref:.1} [ref_lock={ref_lock:.1} ref_tex={ref_tex:.1} ref_sparse={ref_sparse:.1} ref_look={ref_look:.1} ref_other={ref_oth:.1}] srv_rw={sub_rw:.1} prev_wait={sub_pw:.1} exec={sub_ex:.1} sub_rest={sub_oth:.1} | present={pres_ms:.1} | title_other={title_oth:.1} ms{reentry})",
        fd.submits,
    )
}

/// Called once per `PresentX` boundary (`present::present_x_frame`): emits compact per-frame
/// average barrier and coarse CPU-phase breakdowns every ~2 s when `UCL_BARRIER_STATS=1` or
/// `UCL_ACTIVITY=1`, plus one diagnostic line for any individual frame exceeding 1000 ms.
pub(super) fn on_present(frames: u64) {
    if !logging_enabled() {
        return;
    }
    struct PresentWindow {
        win_t: Instant,
        win_f: u64,
        win_s: Snap,
        prev_t: Instant,
        prev_s: Snap,
    }
    static STATE: Mutex<Option<PresentWindow>> = Mutex::new(None);
    let now = Instant::now();
    let mut g = match STATE.try_lock() {
        Ok(g) => g,
        Err(_) => return,
    };
    let cur = Snap::read();
    match g.as_mut() {
        None => {
            *g = Some(PresentWindow {
                win_t: now,
                win_f: frames,
                win_s: cur,
                prev_t: now,
                prev_s: cur,
            });
        }
        Some(st) => {
            let frame_dt_ms = now.duration_since(st.prev_t).as_secs_f64() * 1000.0;
            let frame_d = cur.sub(st.prev_s);
            st.prev_t = now;
            st.prev_s = cur;
            let slow_frame = (frame_dt_ms >= SLOW_FRAME_WALL_MS).then_some((frame_dt_ms, frame_d));

            let dt = now.duration_since(st.win_t).as_secs_f64();
            let df = frames.saturating_sub(st.win_f);
            let window = if dt >= 2.0 && df > 0 {
                let d = cur.sub(st.win_s);
                st.win_t = now;
                st.win_f = frames;
                st.win_s = cur;
                Some((dt, df, d))
            } else {
                None
            };
            drop(g);

            if let Some((wall_ms, fd)) = slow_frame {
                crate::xlog_info!("{}", format_slow_frame_line(frames, wall_ms, fd));
            }

            let Some((dt, df, d)) = window else {
                return;
            };
            let f = df as f64;
            let tot = d.uav_null_total();
            if tot > 0 || d.pc_calls > 0 || d.sc_tp > 0 || d.sc_tex_alias > 0 || d.elided_clean > 0 || d.copy_emitted > 0 || d.copy_would_elide > 0 || d.enh_global > 0 || d.enh_buf > 0 {
                let flush = d.flush_r + d.flush_p;
                let copy_bar_suffix = if copy_barriers_enabled() || d.copy_emitted > 0 || d.copy_would_elide > 0 {
                    format!(
                        " | copy_bar(emit={:.0} would_elide={:.0})",
                        d.copy_emitted as f64 / f,
                        d.copy_would_elide as f64 / f,
                    )
                } else {
                    String::new()
                };
                crate::xlog_info!(
                    "D3D12.X: barriers/frame ({df} f, {:.2} fps): UAV(NULL)={:.0} (146={:.0} flush={:.0} leg_uav={:.0} leg_tr={:.0} scale={:.0} guard={:.0} split={:.0} fixup={:.0} clist={:.0}) | enhanced(global={:.0} buf={:.0}) | scoped={:.0} (title={:.0} tex_alias={:.0} tp={:.0} fb_alias={:.0}) | trans={:.0} alias={:.0} pc_calls={:.0} | wasted(146_tex={:.0} 146_dbl={:.0} leg_tex={:.0}) elided={:.0} elided_clean={:.0}{copy_bar_suffix}",
                    f / dt,
                    tot as f64 / f,
                    d.s146 as f64 / f,
                    flush as f64 / f,
                    d.leg_uav as f64 / f,
                    d.leg_tr as f64 / f,
                    d.scale as f64 / f,
                    d.guard as f64 / f,
                    d.split as f64 / f,
                    d.fixup as f64 / f,
                    d.clist as f64 / f,
                    d.enh_global as f64 / f,
                    d.enh_buf as f64 / f,
                    (d.sc_title + d.sc_tex_alias + d.sc_tp) as f64 / f,
                    d.sc_title as f64 / f,
                    d.sc_tex_alias as f64 / f,
                    d.sc_tp as f64 / f,
                    d.sc_fb as f64 / f,
                    d.trans as f64 / f,
                    d.alias as f64 / f,
                    d.pc_calls as f64 / f,
                    d.w_tex_no_uav as f64 / f,
                    d.w_dbl as f64 / f,
                    d.w_leg_tex as f64 / f,
                    d.elided_sc as f64 / f,
                    d.elided_clean as f64 / f,
                );
            }
            if d.submits > 0 || d.pres > 0 {
                let ms = |us: u64| us as f64 / (1000.0 * f);
                let wall_ms = dt * 1000.0 / f;
                let sub_tot = ms(d.sub_tot);
                let sub_pso = ms(d.sub_pso);
                let sub_ref = ms(d.sub_ref);
                let sub_rw = ms(d.sub_rw);
                let sub_pw = ms(d.sub_pw);
                let sub_ex = ms(d.sub_ex);
                let sub_oth = (sub_tot - sub_pso - sub_ref - sub_rw - sub_pw - sub_ex).max(0.0);
                let pres_ms = ms(d.pres);
                let title_oth = (wall_ms - sub_tot - pres_ms).max(0.0);
                let close_err = super::list_x::close_failures();
                let sparse_none = super::sparse::tile_none_count();
                let mut suffix = String::new();
                if d.pres_reentry_n > 0 {
                    suffix.push_str(&format!(
                        " | present_reentry={:.1} ms ({:.1}/f)",
                        ms(d.pres_reentry_us),
                        d.pres_reentry_n as f64 / f
                    ));
                }
                if close_err > 0 {
                    suffix.push_str(&format!(" | close_err={close_err}"));
                }
                if sparse_none > 0 {
                    suffix.push_str(&format!(" | sparse_tile_none={sparse_none}"));
                }
                suffix.push_str(&present_suffix(d.pres, d.pres_parts, df));
                suffix.push_str(&title_other_suffix(title_oth, d.title_other_ns, df, true));
                suffix.push_str(&rec_parts_suffix(d.rec_other_ns, df, true));
                suffix.push_str(&gap_suffix(&d, df));
                crate::xlog_info!(
                    "D3D12.X: frame CPU ({df} f, wall={wall_ms:.1} ms/f, {:.2} fps): submit={sub_tot:.1} ms ({:.1}/f: defer_pso={sub_pso:.1} refresh={sub_ref:.1} srv_rw={sub_rw:.1} prev_wait={sub_pw:.1} exec={sub_ex:.1} rest={sub_oth:.1}) | present={pres_ms:.1} ms | title_other={title_oth:.1} ms{suffix}",
                    f / dt,
                    d.submits as f64 / f,
                );
            }
        }
    }
}

#[cfg(test)]
mod slow_frame_tests {
    #![cfg(feature = "t-d3d12x-misc")]
    use super::*;

    #[test]
    fn present_thread_gap_uses_same_owner_and_window_only() {
        let start = GapEdge { epoch: 5, wall: Instant::now(), cpu_100ns: 100 };
        let end = GapEdge { wall: start.wall + Duration::from_millis(50), cpu_100ns: 200100, ..start };
        assert_eq!(end.since(start), Some((50_000, 200_000)));
        assert_eq!(end.since(GapEdge { epoch: 4, ..start }), None);
        assert_eq!(end.since(GapEdge { cpu_100ns: 300000, ..start }), None);
        let a = Snap { gap_wall_us: 4000, gap_cpu_100ns: 3000, gap_samples: 1, ..Snap::default() };
        let b = Snap { gap_wall_us: 54000, gap_cpu_100ns: 203000, gap_samples: 4, ..a };
        assert_eq!(gap_suffix(&b.sub(a), 2), " | present_thread_gap_ms(wall=25.00 cpu=10.00 off_cpu=15.00 samples=3)");
        assert!(gap_suffix(&a.sub(b), 1).is_empty());
        assert!(gap_suffix(&b, 0).is_empty());
        assert!(gap_suffix(&Snap { gap_wall_us: 1, ..b }, 1).contains("off_cpu=0.00"));
    }

    #[test]
    fn present_parts_use_the_same_window_and_keep_legacy_fields() {
        let mut start = Snap::default();
        start.pres = 50_000;
        start.pres_parts[PresentPart::Swap as usize] = 20_000;
        let mut end = start;
        end.pres += 202_000;
        end.pres_parts[PresentPart::Swap as usize] += 160_000;
        end.pres_parts[PresentPart::CopyFence as usize] += 32_000;
        let d = end.sub(start);
        let s = present_suffix(d.pres, d.pres_parts, 2);
        assert!(
            s.contains("copy_fence=16.00")
                && s.contains("swap=80.00")
                && s.contains("bvh=0.00")
                && s.contains("other=5.00")
        );
        let mut with_bvh = d;
        with_bvh.pres_parts[PresentPart::Bvh as usize] += 4_000;
        let sb = present_suffix(with_bvh.pres, with_bvh.pres_parts, 2);
        assert!(sb.contains("bvh=2.00") && sb.contains("other=3.00"), "{sb}");
        let line = format_slow_frame_line(17, 1200.0, d);
        assert!(line.contains("present=202.0 | title_other=998.0 ms"));
        assert!(line.contains("swap=160.00") && line.contains("other=10.00"));
        assert!(present_suffix(1, d.pres_parts, 1).contains("other=0.00"));
        assert!(present_suffix(d.pres, d.pres_parts, 0).is_empty());
        assert!(present_suffix(1, [0; PRESENT_PARTS], 1).is_empty());
    }

    #[test]
    fn present_parts_exclude_only_submits_inside_the_measured_part() {
        assert!(present_part(false, PresentPart::Swap).is_none());
        assert!(present_children().is_none());
        let present = begin_present_span();
        begin_submit_span().finish_with_duration(Duration::from_micros(80));
        let timer = PresentTimer {
            part: PresentPart::Queue,
            start: Instant::now(),
            child_us: present_children().unwrap(),
        };
        begin_submit_span().finish_with_duration(Duration::from_micros(40));
        assert_eq!(timer.exclusive(100), 60);
        assert_eq!(timer.exclusive(20), 0);
        drop(timer);
        present.finish_with_duration(Duration::from_micros(200));
        assert!(present_children().is_none());
    }

    #[test]
    fn slow_frame_dominant_picks_largest_phase() {
        assert_eq!(classify_slow_frame_dominant(2400.0, 200.0, 0.0, 10.0, 5.0, 40.0, 50.0), "defer_pso");
        assert_eq!(classify_slow_frame_dominant(10.0, 1850.0, 5.0, 20.0, 5.0, 40.0, 50.0), "refresh");
        assert_eq!(classify_slow_frame_dominant(1.0, 80.0, 0.0, 1100.0, 2.0, 30.0, 0.0), "prev_wait");
        assert_eq!(classify_slow_frame_dominant(0.0, 50.0, 0.0, 10.0, 2.0, 1200.0, 0.0), "present");
        assert_eq!(classify_slow_frame_dominant(0.0, 50.0, 0.0, 10.0, 2.0, 30.0, 1500.0), "title_other");
    }

    #[test]
    fn slow_frame_line_includes_refresh_sub_breakdown_and_preserves_fields() {
        let fd = Snap {
            submits: 6,
            sub_tot: 1_900_000,
            sub_pso: 120_000,
            sub_ref: 1_650_000,
            ref_lock: 820_000,
            ref_tex: 680_000,
            ref_sparse: 90_000,
            ref_look: 35_000,
            sub_rw: 15_000,
            sub_pw: 40_000,
            sub_ex: 25_000,
            pres: 50_000,
            ..Default::default()
        };
        let line = format_slow_frame_line(6146, 2000.0, fd);
        assert_eq!(
            line,
            "D3D12.X: slow frame #6146 (wall=2000.0 ms): dominant=refresh (submits=6: defer_pso=120.0 refresh=1650.0 [ref_lock=820.0 ref_tex=680.0 ref_sparse=90.0 ref_look=35.0 ref_other=25.0] srv_rw=15.0 prev_wait=40.0 exec=25.0 sub_rest=50.0 | present=50.0 | title_other=50.0 ms)"
        );

        // Concurrent relaxed counters slightly exceeding sub_ref clamp ref_other cleanly to 0.0.
        let clamped = Snap {
            submits: 2,
            sub_tot: 1_100_000,
            sub_ref: 1_000_000,
            ref_lock: 600_000,
            ref_tex: 500_000,
            ..Default::default()
        };
        let clamped_line = format_slow_frame_line(7, 1200.0, clamped);
        assert!(clamped_line.contains("refresh=1000.0 [ref_lock=600.0 ref_tex=500.0 ref_sparse=0.0 ref_look=0.0 ref_other=0.0]"));
    }

    #[test]
    fn elide_clean_uav_barriers_defaults_on_and_parses_disable_tokens() {
        assert!(parse_elide_clean_uav_barriers(None));
        assert!(parse_elide_clean_uav_barriers(Some("")));
        assert!(parse_elide_clean_uav_barriers(Some("1")));
        assert!(parse_elide_clean_uav_barriers(Some("true")));
        assert!(!parse_elide_clean_uav_barriers(Some("0")));
        assert!(!parse_elide_clean_uav_barriers(Some(" 0 ")));
        assert!(!parse_elide_clean_uav_barriers(Some("false")));
        assert!(!parse_elide_clean_uav_barriers(Some("OFF")));

        let _off = set_elide_clean_uav_barriers_for_test(false);
        assert!(!elide_clean_uav_barriers_enabled());
        {
            let _on = set_elide_clean_uav_barriers_for_test(true);
            assert!(elide_clean_uav_barriers_enabled());
        }
        assert!(!elide_clean_uav_barriers_enabled());
    }

    #[test]
    fn nested_present_to_submit_timing_does_not_double_count() {
        let before = Snap::read();

        // Simulate `Present` spending 2600 ms total wall time while re-entering
        // `q_execute_command_lists` (e.g. `prev_wait`) for 2000 ms on the same thread.
        let present = begin_present_span();
        let (submit_excl_us, submit_in_present) = {
            let submit = begin_submit_span();
            submit.finish_with_duration(Duration::from_micros(2_000_000))
        };
        let (present_excl_us, present_in_present) =
            present.finish_with_duration(Duration::from_micros(2_600_000));

        let after = Snap::read();
        let d = after.sub(before);

        // `present` gets ONLY its exclusive 600 ms (NOT 2600 ms!), `submit` gets 2000 ms, and
        // `present_reentry` tracks the 1 nested submit call and its 2000 ms duration.
        assert_eq!(submit_excl_us, 2_000_000);
        assert!(submit_in_present, "nested submit inside present must flag present_reentry");
        assert_eq!(present_excl_us, 600_000, "nested submit must be subtracted from enclosing present span");
        assert!(!present_in_present);
        assert!(d.pres >= 600_000 && d.pres < 2_600_000, "present delta={}", d.pres);
        assert!(d.sub_tot >= 2_000_000, "submit delta={}", d.sub_tot);
        assert!(d.pres_reentry_n >= 1, "present_reentry count delta={}", d.pres_reentry_n);
        assert!(d.pres_reentry_us >= 2_000_000, "present_reentry us delta={}", d.pres_reentry_us);

        // Also verify standalone submit outside present does NOT flag present_reentry.
        let (standalone_us, standalone_in_present) =
            begin_submit_span().finish_with_duration(Duration::from_micros(50_000));
        assert_eq!(standalone_us, 50_000);
        assert!(!standalone_in_present);

        // Verify slow-frame formatting keeps `present + submit + title_other == wall` and prints
        // `present_reentry=` cleanly when non-zero.
        let fd = Snap {
            submits: 1,
            sub_tot: 2_000_000,
            sub_pw: 2_000_000,
            pres: 600_000,
            pres_reentry_n: 1,
            pres_reentry_us: 2_000_000,
            ..Default::default()
        };
        let line = format_slow_frame_line(42, 2600.0, fd);
        assert!(line.contains("dominant=prev_wait"), "line={line}");
        assert!(line.contains("present=600.0"), "line={line}");
        assert!(line.contains("title_other=0.0 ms"), "line={line}");
        assert!(line.contains("present_reentry=2000.0 ms (1)"), "line={line}");
    }

    #[test]
    fn title_other_and_rec_parts_format_window_reset_and_clamp_underflow() {
        let mut start = Snap::default();
        start.title_other_ns = [10_000_000, 20_000_000, 30_000_000, 40_000_000];
        start.rec_other_ns = [0, 5_000_000, 15_000_000, 25_000_000];

        let mut end = start;
        end.title_other_ns[TitleOtherPart::WaitFe as usize] += 100_000_000; // +50.00 ms/f over 2f
        end.title_other_ns[TitleOtherPart::Fence as usize] += 40_000_000;   // +20.00 ms/f
        end.title_other_ns[TitleOtherPart::Phys as usize] += 15_000_000;    // +7.50 ms/f
        end.title_other_ns[TitleOtherPart::DefDraw as usize] += 5_000_000;  // +2.50 ms/f
        end.rec_other_ns[TitleOtherPart::Fence as usize] += 12_000_000;     // +6.00 ms/f
        end.rec_other_ns[TitleOtherPart::Phys as usize] += 8_000_000;       // +4.00 ms/f
        end.rec_other_ns[TitleOtherPart::DefDraw as usize] += 2_500_000;    // +1.25 ms/f

        let d = end.sub(start);
        assert_eq!(
            title_other_suffix(182.0, d.title_other_ns, 2, true),
            " | title_other_parts_ms(wait_fe=50.00 fence=20.00 phys=7.50 def_draw=2.50 other=102.00)"
        );
        assert_eq!(
            rec_parts_suffix(d.rec_other_ns, 2, true),
            " | rec_parts_ms(fence=6.00 phys=4.00 def_draw=1.25)"
        );

        // Zero-underflow clamp when relaxed sum exceeds `title_other_ms`.
        assert_eq!(
            title_other_suffix(10.0, d.title_other_ns, 2, true),
            " | title_other_parts_ms(wait_fe=50.00 fence=20.00 phys=7.50 def_draw=2.50 other=0.00)"
        );

        // Window reset: delta against itself yields all zeros cleanly.
        let reset = end.sub(end);
        assert_eq!(
            title_other_suffix(182.0, reset.title_other_ns, 2, true),
            " | title_other_parts_ms(wait_fe=0.00 fence=0.00 phys=0.00 def_draw=0.00 other=182.00)"
        );
        assert_eq!(
            rec_parts_suffix(reset.rec_other_ns, 2, true),
            " | rec_parts_ms(fence=0.00 phys=0.00 def_draw=0.00)"
        );
        assert!(title_other_suffix(182.0, reset.title_other_ns, 2, false).is_empty());
        assert!(rec_parts_suffix(reset.rec_other_ns, 2, false).is_empty());
        assert!(title_other_suffix(182.0, d.title_other_ns, 0, true).is_empty());
        assert!(rec_parts_suffix(d.rec_other_ns, 0, true).is_empty());

        // Slow-frame line includes parts only when non-zero.
        let mut slow = Snap::default();
        slow.pres = 50_000;
        slow.title_other_ns[TitleOtherPart::WaitFe as usize] = 300_000_000;
        slow.rec_other_ns[TitleOtherPart::Phys as usize] = 120_000_000;
        let slow_line = format_slow_frame_line(99, 1200.0, slow);
        assert!(
            slow_line.contains("title_other_parts_ms(wait_fe=300.00 fence=0.00 phys=0.00 def_draw=0.00 other=850.00)"),
            "{slow_line}"
        );
        assert!(
            slow_line.contains("rec_parts_ms(fence=0.00 phys=120.00 def_draw=0.00)"),
            "{slow_line}"
        );
    }

    #[test]
    fn title_other_span_routes_present_vs_worker_and_excludes_nested_or_submit_spans() {
        static PRESENT_TID_TEST_LOCK: Mutex<()> = Mutex::new(());
        let _lock = PRESENT_TID_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_tid = PRESENT_TID.swap(current_tid(), Ordering::SeqCst);
        struct RestoreTid(u32);
        impl Drop for RestoreTid {
            fn drop(&mut self) {
                PRESENT_TID.store(self.0, Ordering::SeqCst);
            }
        }
        let _restore = RestoreTid(prev_tid);
        let _on = set_logging_enabled_for_test(true);

        let before = Snap::read();
        {
            let outer = title_other_span(TitleOtherPart::WaitFe);
            assert!(outer.is_some(), "present thread outside Submit/Present must record");
            assert!(
                title_other_span(TitleOtherPart::Fence).is_none(),
                "nested TitleOtherSpan on same thread must be suppressed"
            );
            std::thread::sleep(Duration::from_millis(2));
            drop(outer);
        }
        {
            let _submit = begin_submit_span();
            assert!(
                title_other_span(TitleOtherPart::Fence).is_none(),
                "TitleOtherSpan inside Submit must be suppressed to avoid double-counting"
            );
        }
        {
            let _present = begin_present_span();
            assert!(
                title_other_span(TitleOtherPart::Phys).is_none(),
                "TitleOtherSpan inside Present must be suppressed to avoid double-counting"
            );
        }

        // Spawn a worker thread (different TID from PRESENT_TID): must accumulate in REC_OTHER_NS.
        std::thread::spawn(|| {
            let _worker_on = set_logging_enabled_for_test(true);
            let span = title_other_span(TitleOtherPart::Phys);
            assert!(span.is_some(), "worker thread must record into rec_parts_ms");
            std::thread::sleep(Duration::from_millis(2));
            drop(span);
        })
        .join()
        .unwrap();

        let after = Snap::read().sub(before);
        assert!(
            after.title_other_ns[TitleOtherPart::WaitFe as usize] > 0,
            "present thread WaitFe span must land in TITLE_OTHER_NS"
        );
        assert!(
            after.rec_other_ns[TitleOtherPart::Phys as usize] > 0,
            "worker thread Phys span must land in REC_OTHER_NS"
        );
    }

    #[test]
    fn parse_copy_barriers_defaults_on() {
        for on in [None, Some(""), Some("1"), Some(" 1 "), Some("true"), Some("TRUE"), Some("on"), Some("On")] {
            assert!(parse_copy_barriers(on), "expected ON for {on:?}");
        }
        for off in [Some("0"), Some(" 0 "), Some("false"), Some("FALSE"), Some("off"), Some("OFF")] {
            assert!(!parse_copy_barriers(off), "expected OFF for {off:?}");
        }
    }
}

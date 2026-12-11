//! Record-time accounting and first-hit logging for GPU virtual addresses handed to D3D12 that
//! are zero, unbacked, missing a window buffer, or run past their backing resource.
//!
//! Controlled by `UCL_VA_CHECK` (on by default; `0` turns it off). Recording paths pay only a
//! relaxed gate load plus arithmetic/existing loads; hits pay one atomic `fetch_add`, with full
//! detail logged only on the first hit per `(Site, Reason)`. Summaries are pure atomic reads with
//! no locks so they are safe inside the device-removal report.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Site {
    PcRootCbv = 0,
    PcRootSrv = 1,
    PcRootUav = 2,
    AbiGfx = 3,
    AbiCompute = 4,
    TwoPassCompute = 5,
    TwoPassGraphics = 6,
    ConsoleList = 7,
    TranslatedRootAbi = 8,
    TranslatedRootTwoPass = 9,
    TranslatedRootConsoleList = 10,
    IndirectGuard = 11,
    IndirectClamp = 12,
    IndirectSlicer = 13,
    IndirectPcExec = 14,
    IndirectTranslatedExec = 15,
    IndirectPcCompute = 16,
    DescCbv = 17,
    DescBufferSrv = 18,
    DescBufferUav = 19,
    DescBvh = 20,
    VertexIndex = 21,
}

impl Site {
    const COUNT: usize = 22;

    const ALL: [Site; Self::COUNT] = [
        Site::PcRootCbv,
        Site::PcRootSrv,
        Site::PcRootUav,
        Site::AbiGfx,
        Site::AbiCompute,
        Site::TwoPassCompute,
        Site::TwoPassGraphics,
        Site::ConsoleList,
        Site::TranslatedRootAbi,
        Site::TranslatedRootTwoPass,
        Site::TranslatedRootConsoleList,
        Site::IndirectGuard,
        Site::IndirectClamp,
        Site::IndirectSlicer,
        Site::IndirectPcExec,
        Site::IndirectTranslatedExec,
        Site::IndirectPcCompute,
        Site::DescCbv,
        Site::DescBufferSrv,
        Site::DescBufferUav,
        Site::DescBvh,
        Site::VertexIndex,
    ];

    pub(super) const fn name(self) -> &'static str {
        match self {
            Site::PcRootCbv => "pc_root_cbv",
            Site::PcRootSrv => "pc_root_srv",
            Site::PcRootUav => "pc_root_uav",
            Site::AbiGfx => "abi_gfx",
            Site::AbiCompute => "abi_compute",
            Site::TwoPassCompute => "two_pass_compute",
            Site::TwoPassGraphics => "two_pass_graphics",
            Site::ConsoleList => "console_list",
            Site::TranslatedRootAbi => "translated_root_abi",
            Site::TranslatedRootTwoPass => "translated_root_two_pass",
            Site::TranslatedRootConsoleList => "translated_root_console_list",
            Site::IndirectGuard => "indirect_guard",
            Site::IndirectClamp => "indirect_clamp",
            Site::IndirectSlicer => "indirect_slicer",
            Site::IndirectPcExec => "indirect_pc_exec",
            Site::IndirectTranslatedExec => "indirect_translated_exec",
            Site::IndirectPcCompute => "indirect_pc_compute",
            Site::DescCbv => "desc_cbv",
            Site::DescBufferSrv => "desc_buffer_srv",
            Site::DescBufferUav => "desc_buffer_uav",
            Site::DescBvh => "desc_bvh",
            Site::VertexIndex => "vertex_index",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Reason {
    Zero = 0,
    Unbacked = 1,
    PastEnd = 2,
    WindowMissing = 3,
    IoFallback = 4,
    ConsoleVa = 5,
    RawRecords = 6,
    NoTitleRootSig = 7,
}

impl Reason {
    const COUNT: usize = 8;

    const ALL: [Reason; Self::COUNT] = [
        Reason::Zero,
        Reason::Unbacked,
        Reason::PastEnd,
        Reason::WindowMissing,
        Reason::IoFallback,
        Reason::ConsoleVa,
        Reason::RawRecords,
        Reason::NoTitleRootSig,
    ];

    pub(super) const fn name(self) -> &'static str {
        match self {
            Reason::Zero => "zero",
            Reason::Unbacked => "unbacked",
            Reason::PastEnd => "past_end",
            Reason::WindowMissing => "window_missing",
            Reason::IoFallback => "io_fallback",
            Reason::ConsoleVa => "console_va",
            Reason::RawRecords => "raw_records",
            Reason::NoTitleRootSig => "no_title_root_sig",
        }
    }
}

const SLOTS: usize = Site::COUNT * Reason::COUNT;

#[inline]
const fn slot_index(site: Site, reason: Reason) -> usize {
    site as usize * Reason::COUNT + reason as usize
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cover {
    Window { k: usize, buf: u64, room: u64 },
    PcBuffer { room: u64 },
    None,
}

impl std::fmt::Display for Cover {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Cover::Window { k, buf, room } => write!(f, "window {k} buf={buf:#x} room={room:#x}"),
            Cover::PcBuffer { room } => write!(f, "pc buffer room={room:#x}"),
            Cover::None => f.write_str("none"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Detail {
    pub console: u64,
    pub pc: u64,
    pub bytes: u64,
    pub cover: Cover,
    pub list: usize,
    pub label: u64,
    pub cause: Option<&'static str>,
}

pub(super) struct Counters {
    counts: [AtomicU64; SLOTS],
    last: [AtomicU64; SLOTS],
}

impl Counters {
    pub(super) const fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; SLOTS],
            last: [const { AtomicU64::new(0) }; SLOTS],
        }
    }

    pub(super) fn note(&self, site: Site, reason: Reason, detail: impl FnOnce() -> Detail) -> Option<String> {
        let idx = slot_index(site, reason);
        let n = self.counts[idx].fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 {
            let d = detail();
            Some(format_hit(site, reason, &d))
        } else {
            None
        }
    }

    #[cfg(test)]
    pub(super) fn count(&self, site: Site, reason: Reason) -> u64 {
        self.counts[slot_index(site, reason)].load(Ordering::Relaxed)
    }

    pub(super) fn summary_line(&self, tag: &str) -> Option<String> {
        let mut changed = false;
        let mut entries = Vec::new();
        for site in Site::ALL {
            for reason in Reason::ALL {
                let idx = slot_index(site, reason);
                let cur = self.counts[idx].load(Ordering::Relaxed);
                if cur == 0 {
                    continue;
                }
                let prev = self.last[idx].load(Ordering::Relaxed);
                if cur != prev {
                    changed = true;
                }
                entries.push((idx, site, reason, cur));
            }
        }
        if !changed {
            return None;
        }
        let mut out = format!("D3D12.X: va-check summary ({tag}):");
        for (idx, site, reason, cur) in entries {
            self.last[idx].store(cur, Ordering::Relaxed);
            use std::fmt::Write as _;
            let _ = write!(out, " {}/{}={}", site.name(), reason.name(), cur);
        }
        Some(out)
    }
}

static COUNTS: Counters = Counters::new();

/// Whether record-time GPU VA checking is enabled (`UCL_VA_CHECK`, on by default; `0` disables).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("UCL_VA_CHECK").as_deref().map(str::trim), Ok("0" | "false" | "off")))
}

/// Record one `(site, reason)` hit; only the first hit invokes `detail` and logs a warning line.
pub(super) fn note(site: Site, reason: Reason, detail: impl FnOnce() -> Detail) {
    if !on() {
        return;
    }
    if let Some(line) = COUNTS.note(site, reason, detail) {
        crate::xlog_warn!("{line}");
    }
}

#[cfg(test)]
pub(super) fn count_for_test(site: Site, reason: Reason) -> u64 {
    COUNTS.count(site, reason)
}

/// Emit one summary line with all non-zero counters if any counter changed since the last summary.
/// Pure atomic reads (no locks) so it is safe to call inside the device-removal report.
pub(super) fn summary(tag: &str) {
    if !on() {
        return;
    }
    if let Some(line) = COUNTS.summary_line(tag) {
        crate::xlog_warn!("{line}");
    }
}

/// All non-zero `*/raw_records` totals across the whole run (independent of the last delta
/// summary), using pure atomic loads with no locks.
pub(super) fn raw_records_summary() -> Option<String> {
    if !on() {
        return None;
    }
    let mut parts = Vec::new();
    for site in Site::ALL {
        let cur = COUNTS.counts[slot_index(site, Reason::RawRecords)].load(Ordering::Relaxed);
        if cur != 0 {
            parts.push(format!("{}/{}={cur}", site.name(), Reason::RawRecords.name()));
        }
    }
    (!parts.is_empty()).then(|| parts.join(" "))
}

fn list_type_name(list: usize) -> &'static str {
    if list == 0 {
        return "none";
    }
    match super::list_x::tracked_list_type(list as *mut c_void) {
        Some(D3D12_COMMAND_LIST_TYPE_DIRECT) => "direct",
        Some(D3D12_COMMAND_LIST_TYPE_BUNDLE) => "bundle",
        Some(D3D12_COMMAND_LIST_TYPE_COMPUTE) => "compute",
        Some(D3D12_COMMAND_LIST_TYPE_COPY) => "copy",
        Some(_) => "other",
        None => "unknown",
    }
}

fn format_hit(site: Site, reason: Reason, d: &Detail) -> String {
    let ty = list_type_name(d.list);
    let frame = super::present::frames();
    match d.cause {
        Some(cause) => format!(
            "D3D12.X: va-check {} {}: console={:#x} pc={:#x} bytes={} cover={} list={:#x}({}) frame={} pso={:#x} cause={}",
            site.name(),
            reason.name(),
            d.console,
            d.pc,
            d.bytes,
            d.cover,
            d.list,
            ty,
            frame,
            d.label,
            cause,
        ),
        None => format!(
            "D3D12.X: va-check {} {}: console={:#x} pc={:#x} bytes={} cover={} list={:#x}({}) frame={} pso={:#x}",
            site.name(),
            reason.name(),
            d.console,
            d.pc,
            d.bytes,
            d.cover,
            d.list,
            ty,
            frame,
            d.label,
        ),
    }
}

/// Helper for callers building a first-hit `Detail` for a PSO pointer (resolves `pso_shaders` id).
pub(super) fn pso_label(pso: usize) -> u64 {
    if pso == 0 {
        return 0;
    }
    super::real::pso_shaders(pso).map_or(pso as u64, |(a, _)| a)
}

/// Classify a console GPU address `va` (`bytes` accessed) against the UMA memory windows:
/// - `va == 0` -> `Zero`
/// - `k >= shader_windows` (or `va < base`) -> `None` (shader switch default arm reads 0)
/// - `window_va(k) == None` -> `WindowMissing`
/// - `off >= buffer_size(k)` or `off + bytes > buffer_size(k)` -> `PastEnd`
/// - otherwise -> `None`
pub(super) fn classify_window(
    va: u64,
    bytes: u64,
    base: u64,
    shader_windows: usize,
    buffer_size: impl Fn(usize) -> u64,
    window_va: impl Fn(usize) -> Option<u64>,
) -> Option<Reason> {
    if va == 0 {
        return Some(Reason::Zero);
    }
    let rel = va.checked_sub(base)?;
    let k = (rel >> 32) as usize;
    if k >= shader_windows {
        return None;
    }
    if window_va(k).is_none() {
        return Some(Reason::WindowMissing);
    }
    let off = rel & 0xFFFF_FFFF;
    let size = buffer_size(k);
    if off >= size || off.checked_add(bytes).is_none_or(|end| end > size) {
        return Some(Reason::PastEnd);
    }
    None
}

/// Build `Cover` for a console address `va` inside UMA windows (called only inside first-hit closures).
pub(super) fn window_cover(va: u64, base: u64, shader_windows: usize, buffer_size: impl Fn(usize) -> u64) -> Cover {
    let Some(rel) = va.checked_sub(base) else {
        return Cover::None;
    };
    let k = (rel >> 32) as usize;
    if k >= shader_windows {
        return Cover::None;
    }
    let off = rel & 0xFFFF_FFFF;
    let buf = buffer_size(k);
    Cover::Window { k, buf, room: buf.saturating_sub(off) }
}

/// Whether reading `bytes` at `off` runs past a buffer of `width` bytes (or overflows `u64`).
pub(super) fn args_past_width(off: u64, bytes: u64, width: u64) -> bool {
    off.checked_add(bytes).is_none_or(|end| end > width)
}

#[cfg(test)]
mod tests;

//! Diagnostic (`UCL_ACTIVITY` or `UCL_TRACE_ZERO_SCAN=window`): what the title ever named in the coherent windows, in pages of
//! 64 KiB, so the zero scan can tell zeros nothing uses from zeros the GPU may write.
//!
//! Marked are the buffers the title placed there, with whether a view may write them, and the GPU
//! writes UCL sees an address of: lists' copies, fills and immediates, views by address and root
//! views (of those only the page of the address). Marks stay when a buffer goes. Not seen are writes
//! of shaders to addresses they compute, and what builds of acceleration structures write.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::OnceLock;

pub(crate) mod idle;
mod pieces;
pub(crate) mod strangers;
pub(crate) mod watched;

const PAGE: usize = 0x1_0000;
const PIECE: usize = 2 << 20;
/// a buffer was placed there
const BUFFER: u8 = 1;
/// and one that a view may write
const WRITABLE: u8 = 2;
/// the GPU was told to write there
const WRITTEN: u8 = 4;
/// the CPU wrote there, the title or UCL (`measuring` only: from the write watch, as it is reset)
const CPU: u8 = 8;
/// a root view that writes begins there: how far it writes is not known
const ROOT: u8 = 16;

/// The marks of one window.
struct Marks {
    base: usize,
    pages: Box<[AtomicU8]>,
    pieces: pieces::Pieces,
    idle: idle::State,
    stamps: strangers::Stamps,
}

impl Marks {
    fn new(base: usize, size: usize) -> Marks {
        Marks { base, pages: (0..size.div_ceil(PAGE)).map(|_| AtomicU8::new(0)).collect(), pieces: pieces::Pieces::new(size), idle: idle::State::new(size), stamps: strangers::Stamps::new(size, strangers::on()) }
    }

    /// the pages of `[va, va + len)` in this window
    fn of(&self, va: usize, len: usize) -> &[AtomicU8] {
        let n = self.pages.len();
        let from = (va.max(self.base) - self.base) / PAGE;
        let to = va.saturating_add(len).saturating_sub(self.base).div_ceil(PAGE).min(n);
        &self.pages[from.min(to)..to]
    }
}

static MARKS: OnceLock<Vec<Marks>> = OnceLock::new();
/// root views the GPU may write whose address no buffer was placed at (how much they write is not known)
static LOOSE: AtomicU64 = AtomicU64::new(0);

/// Whether anything is marked.
pub(crate) fn on() -> bool {
    crate::hle::d3d12x::memory_report::enabled() || measuring() || strangers::on() || idle::live().is_some()
}

fn marks() -> &'static [Marks] {
    if !on() {
        return &[];
    }
    let Some(u) = crate::gpu::uma::get() else { return &[] };
    MARKS.get_or_init(|| u.committed_ranges().into_iter().map(|(base, size)| Marks::new(base, size)).collect())
}

fn mark(marks: &[Marks], va: usize, len: usize, bits: u8) {
    for m in marks {
        for p in m.of(va, len) {
            if p.load(Ordering::Relaxed) & bits != bits {
                p.fetch_or(bits, Ordering::SeqCst);
            }
        }
        pieces::marked(m, va, len, bits);
        idle::marked(m, va, len, bits);
    }
}

/// The title placed a buffer at its address; `writable`: it allows views that write.
pub(crate) fn buffer(va: usize, len: usize, writable: bool) {
    buffer_at(marks(), va, len, writable);
}

fn buffer_at(marks: &[Marks], va: usize, len: usize, writable: bool) {
    mark(marks, va, len, if writable { BUFFER | WRITABLE } else { BUFFER });
}

/// The GPU is to write `[va, va + len)`; 1 byte: a root view, of which only the address is known.
pub(crate) fn written(va: usize, len: usize) {
    written_at(marks(), va, len);
}

fn written_at(marks: &[Marks], va: usize, len: usize) {
    if len == 1 && loose(marks, va) {
        LOOSE.fetch_add(1, Ordering::Relaxed);
    }
    mark(marks, va, len, if len == 1 { WRITTEN | ROOT } else { WRITTEN });
}

/// The block `[va, va + len)` of a window is given back.
pub(crate) fn gone(va: usize, len: usize) {
    gone_at(marks(), va, len);
}

fn gone_at(marks: &[Marks], va: usize, len: usize) {
    for m in marks {
        pieces::gone(m, va, len);
        idle::gone(m, va, len);
        strangers::known(m, va, len);
    }
}

/// The title set a stream output target: `bytes` at `va`, and its counter at `counter`.
pub(crate) fn stream_out(va: usize, bytes: usize, counter: usize) {
    pieces::STREAM_OUT.fetch_add(1, Ordering::Relaxed);
    written(va, bytes);
    written(counter, 8);
}

/// An acceleration structure (or what is asked about one) is written from `va` on: the size is not
/// known, as of a root view.
pub(crate) fn structure(va: usize) {
    pieces::STRUCTURES.fetch_add(1, Ordering::Relaxed);
    written(va, 1);
}

/// The title made a command signature whose commands have a view that writes.
pub(crate) fn writing_signature() {
    pieces::SIGNATURES.fetch_add(1, Ordering::Relaxed);
}

/// `UCL_TRACE_ZERO_SCAN=window`: which pages of the windows nothing is known to
/// have written, and whether that is true (`measure`).
pub(crate) fn measuring() -> bool {
    #[cfg(all(test, feature = "t-core-host"))]
    if tests::MEASURING.with(|m| m.get()) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_TRACE_ZERO_SCAN").is_ok_and(|v| v.trim().eq_ignore_ascii_case("window")))
}

/// Whether the stores of the CPU are to be reported here as they leave the write watch.
pub(crate) fn told_of_stores() -> bool {
    measuring() || strangers::on()
}

/// The write watch had `pages` (4 KiB each) as written, and has them no more.
pub(crate) fn cpu_pages(pages: &[usize]) {
    let marks = marks();
    let mut last = usize::MAX;
    for &p in pages {
        marks.iter().for_each(|m| strangers::known(m, p, 0x1000));
        if p / PAGE != last {
            last = p / PAGE;
            mark(marks, p, 1, CPU);
        }
    }
}

/// The CPU wrote `[va, va + len)`, which the write watch is about to forget.
pub(crate) fn cpu(va: usize, len: usize) {
    marks().iter().for_each(|m| strangers::known(m, va, len));
    mark(marks(), va, len, CPU);
}

/// Pages found with something in them that nothing was known to have written, as their block was
/// handed out again or decommitted.
static FOUND_LATE: AtomicU64 = AtomicU64::new(0);

/// A kernel call or UCL is about to write `[va, va + len)`.
pub(crate) fn needed(va: usize, len: usize) {
    if strangers::on() {
        marks().iter().for_each(|m| strangers::known(m, va, len));
    }
    if idle::live().is_some() {
        mark(marks(), va, len, CPU);
    }
}

/// Zero `[p, p + len)`, the title's memory in a window. While measuring, and with idle pieces, only what is not zero yet
/// is written, so that the write watch does not take a new block for one the CPU wrote.
pub(crate) unsafe fn zero(p: *mut u8, len: usize) {
    if !measuring() && idle::live().is_none() {
        return std::ptr::write_bytes(p, 0, len);
    }
    let (at, end) = (p as usize, p as usize + len);
    let mut looked = false;
    let mut from = at;
    while from < end {
        let to = ((from / PAGE + 1) * PAGE).min(end);
        let bytes = std::slice::from_raw_parts_mut(from as *mut u8, to - from);
        if bytes.iter().any(|&b| b != 0) {
            if !looked {
                looked = true;
                if let Some(w) = crate::hle::d3d12x::title_textures::written_still(at, len) {
                    cpu_pages(&w);
                }
            }
            if marks().iter().any(|m| m.of(from, 1).first().is_some_and(|b| b.load(Ordering::Relaxed) & (CPU | WRITABLE | WRITTEN) == 0)) {
                FOUND_LATE.fetch_add(1, Ordering::Relaxed);
            }
            bytes.fill(0);
        }
        from = to;
    }
}

/// whether `va` is in a window, and no buffer was ever placed there
fn loose(marks: &[Marks], va: usize) -> bool {
    marks.iter().any(|m| m.of(va, 1).first().is_some_and(|p| p.load(Ordering::Relaxed) & BUFFER == 0))
}

/// The bytes of some memory: all, and those in whole aligned pieces of 2 MiB.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Size {
    pub bytes: u64,
    pub pieces: u64,
}

impl Size {
    /// of `[start, start + len)` ranges, sorted and apart
    fn of(ranges: &[(usize, usize)]) -> Size {
        let whole = |&(at, len): &(usize, usize)| ((at + len) / PIECE * PIECE).saturating_sub(at.next_multiple_of(PIECE)) as u64;
        Size { bytes: ranges.iter().map(|r| r.1 as u64).sum(), pieces: ranges.iter().map(whole).sum() }
    }
}

impl std::fmt::Display for Size {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{} MB ({} in whole 2 MiB pieces)", self.bytes >> 20, self.pieces >> 20)
    }
}

/// Zeros of the coherent windows by what was named there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZeroUse {
    pub zero: Size,
    /// no buffer is there now
    pub no_buffer_now: Size,
    /// no buffer ever was, and no GPU write was named
    pub never_named: Size,
    /// buffers at most, none that a view may write, and no GPU write named
    pub never_written: Size,
    /// no GPU write was named; buffers a view may write are in it
    pub no_write_named: Size,
}

/// Split `zeros` (`(address, bytes)`, sorted and apart); `live`: the buffers there are now.
pub(super) fn split(zeros: &[(usize, usize)], live: &[(usize, usize)]) -> ZeroUse {
    split_by(marks(), zeros, live)
}

fn split_by(marks: &[Marks], zeros: &[(usize, usize)], live: &[(usize, usize)]) -> ZeroUse {
    let without = |bits: u8| {
        let mut out = Vec::new();
        for &(at, len) in zeros {
            for m in marks {
                let first = (at.max(m.base) - m.base) / PAGE;
                for (k, p) in m.of(at, len).iter().enumerate() {
                    let page = m.base + (first + k) * PAGE;
                    let (from, to) = (page.max(at), (page + PAGE).min(at + len));
                    if p.load(Ordering::Relaxed) & bits == 0 {
                        super::push_coalesced_range(&mut out, from, to - from);
                    }
                }
            }
        }
        Size::of(&out)
    };
    ZeroUse {
        zero: Size::of(zeros),
        no_buffer_now: Size::of(&super::subtract_ranges(zeros, live)),
        never_named: without(BUFFER | WRITABLE | WRITTEN),
        never_written: without(WRITABLE | WRITTEN),
        no_write_named: without(WRITTEN),
    }
}

impl std::fmt::Display for ZeroUse {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "zero {}; no buffer there now {}; never a buffer nor a GPU write {}; never one the GPU may write {}; no GPU write named {}",
            self.zero, self.no_buffer_now, self.never_named, self.never_written, self.no_write_named
        )
    }
}

/// What was found of the title's memory in the windows, in pages of 64 KiB.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Found {
    /// zero, and nothing is known to have written there: memory it could do without
    spare: Size,
    /// of that, where a buffer (for reading only) was placed
    spare_buffer: Size,
    /// zero, but in a buffer that a view may write
    zero_writable: Size,
    /// not zero, and only a view can have written there
    by_view: Size,
    /// not zero, and nothing is known to have written there: something writes unseen
    unknown: Vec<(usize, usize)>,
}

/// `title`: the title's memory there, `zeros`: what of it is zero (both sorted and apart).
fn find(marks: &[Marks], title: &[(usize, usize)], zeros: &[(usize, usize)]) -> Found {
    let pages = |ranges: &[(usize, usize)], want: &dyn Fn(u8) -> bool| {
        let mut out = Vec::new();
        for &(at, len) in ranges {
            for m in marks {
                let first = (at.max(m.base) - m.base) / PAGE;
                for (k, p) in m.of(at, len).iter().enumerate() {
                    let page = m.base + (first + k) * PAGE;
                    let (from, to) = (page.max(at), (page + PAGE).min(at + len));
                    if want(p.load(Ordering::Relaxed)) {
                        super::push_coalesced_range(&mut out, from, to - from);
                    }
                }
            }
        }
        out
    };
    let data = super::subtract_ranges(title, zeros);
    let known = CPU | WRITABLE | WRITTEN;
    Found {
        spare: Size::of(&pages(zeros, &|b| b & known == 0)),
        spare_buffer: Size::of(&pages(zeros, &|b| b & (known | BUFFER) == BUFFER)),
        zero_writable: Size::of(&pages(zeros, &|b| b & known == WRITABLE)),
        by_view: Size::of(&pages(&data, &|b| b & known == WRITABLE)),
        unknown: pages(&data, &|b| b & known == 0),
    }
}

/// `UCL_ZERO_MAP=<folder>`: a byte per page of 64 KiB of each window at each scan, in
/// `<window>-<scan>.bin`: its marks, 0x20 not zero, 0x40 the title's, 0x80 under a texture whose
/// pixels are elsewhere.
fn save_map(marks: &[Marks], title: &[(usize, usize)], zeros: &[(usize, usize)], textures: &[(usize, usize)]) {
    static SCAN: AtomicU64 = AtomicU64::new(0);
    let Some(dir) = std::env::var_os("UCL_ZERO_MAP") else { return };
    let scan = SCAN.fetch_add(1, Ordering::Relaxed);
    let data = super::subtract_ranges(title, zeros);
    for m in marks {
        let mut map: Vec<u8> = m.pages.iter().map(|p| p.load(Ordering::Relaxed)).collect();
        for (ranges, bit) in [(&data[..], 0x20), (title, 0x40), (textures, 0x80)] {
            for &(at, len) in ranges {
                let first = (at.max(m.base) - m.base) / PAGE;
                let n = m.of(at, len).len();
                map.iter_mut().skip(first).take(n).for_each(|b| *b |= bit);
            }
        }
        if let Err(e) = std::fs::write(std::path::Path::new(&dir).join(format!("{:x}-{scan}.bin", m.base)), map) {
            crate::xlog_warn!("zero-scan: the map of the window at {:#x} was not written: {e}", m.base);
        }
    }
}

/// The lines of a scan about memory nothing is known to have written (`measuring`). The content was
/// read before: what the CPU wrote by then is in the write watch or marked. A look that takes a
/// page from the one and has yet to mark it can hide it for a moment, so only a page found by two
/// scans in a row counts.
pub(super) fn measure(title: &[(usize, usize)], zeros: &[(usize, usize)], textures: &[(usize, usize)]) -> Vec<String> {
    static BEFORE: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
    if !measuring() {
        return Vec::new();
    }
    let Some(u) = crate::gpu::uma::get() else { return Vec::new() };
    let marks = marks();
    for (at, len) in u.watch_regions() {
        if marks.iter().all(|m| m.of(at, len).is_empty()) {
            continue;
        }
        match unsafe { crate::hle::d3d12x::title_textures::written_still(at, len) } {
            Some(w) => cpu_pages(&w),
            None => return vec![format!("not measured: the write watch of {at:#x}+{len:#x} cannot be read")],
        }
    }
    save_map(marks, title, zeros, textures);
    let f = find(marks, title, zeros);
    let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
    let again = super::intersect_ranges(&f.unknown, &before);
    let mut out = vec![format!(
        "written by nothing known: zero {} (in buffers for reading {}); zero, a view may write it {}; not zero: a view alone may have {}, nothing known {}, of it at the scan before too {}, {} pages found so as their block went",
        f.spare,
        f.spare_buffer,
        f.zero_writable,
        f.by_view,
        Size::of(&f.unknown),
        Size::of(&again),
        FOUND_LATE.load(Ordering::Relaxed)
    )];
    let mut most = again;
    most.sort_by_key(|r| std::cmp::Reverse(r.1));
    for &(at, len) in most.iter().take(24) {
        let block = u.block_of(at).map_or("no block".into(), |(b, n)| format!("block {b:#x}+{n:#x}"));
        out.push(format!("written unseen: {at:#x}+{len:#x}, {block}"));
    }
    *before = f.unknown;
    static TRACK: OnceLock<std::sync::Mutex<pieces::Track>> = OnceLock::new();
    let mut track = TRACK.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    let scan = track.scan(marks, &pieces::Seen { title, zeros, textures }, &|p| u.block_of(p));
    out.extend(track.lines(&scan));
    out
}

/// Root views that write, at addresses no buffer was placed at.
pub(super) fn loose_root_views() -> u64 {
    LOOSE.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests;

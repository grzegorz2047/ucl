//! Diagnostic (`UCL_ACTIVITY`): what the title ever named in the coherent windows, in pages of
//! 64 KiB, so the zero scan can tell zeros nothing uses from zeros the GPU may write.
//!
//! Marked are the buffers the title placed there, with whether a view may write them, and the GPU
//! writes UCL sees an address of: lists' copies, fills and immediates, views by address and root
//! views (of those only the page of the address). Marks stay when a buffer goes. Not seen are writes
//! of shaders to addresses they compute, and what builds of acceleration structures write.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::OnceLock;

const PAGE: usize = 0x1_0000;
const PIECE: usize = 2 << 20;
/// a buffer was placed there
const BUFFER: u8 = 1;
/// and one that a view may write
const WRITABLE: u8 = 2;
/// the GPU was told to write there
const WRITTEN: u8 = 4;

/// The marks of one window.
struct Marks {
    base: usize,
    pages: Box<[AtomicU8]>,
}

impl Marks {
    fn new(base: usize, size: usize) -> Marks {
        Marks { base, pages: (0..size.div_ceil(PAGE)).map(|_| AtomicU8::new(0)).collect() }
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

fn marks() -> &'static [Marks] {
    if !crate::hle::d3d12x::memory_report::enabled() {
        return &[];
    }
    let Some(u) = crate::gpu::uma::get() else { return &[] };
    MARKS.get_or_init(|| u.committed_ranges().into_iter().map(|(base, size)| Marks::new(base, size)).collect())
}

fn mark(marks: &[Marks], va: usize, len: usize, bits: u8) {
    for m in marks {
        for p in m.of(va, len) {
            if p.load(Ordering::Relaxed) & bits != bits {
                p.fetch_or(bits, Ordering::Relaxed);
            }
        }
    }
}

/// The title placed a buffer at its address; `writable`: it allows views that write.
pub(crate) fn buffer(va: usize, len: usize, writable: bool) {
    mark(marks(), va, len, if writable { BUFFER | WRITABLE } else { BUFFER });
}

/// The GPU is to write `[va, va + len)`; 1 byte: a root view, of which only the address is known.
pub(crate) fn written(va: usize, len: usize) {
    let marks = marks();
    if len == 1 && loose(marks, va) {
        LOOSE.fetch_add(1, Ordering::Relaxed);
    }
    mark(marks, va, len, WRITTEN);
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

/// Root views that write, at addresses no buffer was placed at.
pub(super) fn loose_root_views() -> u64 {
    LOOSE.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests;

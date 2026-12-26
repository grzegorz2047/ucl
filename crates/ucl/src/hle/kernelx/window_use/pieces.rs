//! Diagnostic (`UCL_TRACE_ZERO_SCAN=window`): whole pieces of 2 MiB under placed textures that the
//! title's memory could do without, followed from scan to scan. Nothing is taken or protected: a
//! piece is only noted as held, and what would have needed its memory back is counted.
//!
//! Held is a piece that at a scan lies whole in one block of the title's, reads as zero, is covered
//! to the byte by live textures whose pixels are elsewhere, has no mark (`super::mark`), and has no
//! root view that writes in the `REACH` before it. Marks stay for good, so a list recorded or a view
//! made before the scan counts too. A held piece is lost at the mark, not at the next scan; the rest
//! is looked at again by every scan. Not seen are writes of shaders to addresses they compute.

use super::{Marks, BUFFER, CPU, PAGE, PIECE, ROOT, WRITABLE, WRITTEN};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;

/// How far a root view may write: it has an address only.
pub(super) const REACH: usize = 16 << 20;

const HELD: u8 = 1;
/// lost to something that is no write itself: whether one follows is still looked for
const LEFT: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum Why {
    /// a buffer that no view may write was placed there
    ReadBuffer,
    /// a buffer that a view may write was
    Buffer,
    /// a root view that writes begins less than `REACH` before it
    Reach,
    /// the GPU was told to write there, a root view that begins there is one
    Gpu,
    Cpu,
    /// the block went, or is another one
    Block,
    /// no textures cover all of it any more
    Texture,
    /// not zero at two scans in a row, and nothing known wrote it
    Unknown,
}

const WHY: [&str; 8] = [
    "a buffer for reading",
    "a buffer a view may write",
    "a root view before it",
    "a GPU write",
    "a CPU write",
    "its block gone",
    "its texture gone",
    "content of unknown origin",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Loss {
    pub(super) piece: usize,
    pub(super) why: Why,
    /// the address that was named
    pub(super) at: usize,
    /// lost before, to something that is no write: this is the write that followed
    pub(super) later: bool,
}

/// The pieces of one window.
pub(super) struct Pieces {
    state: Box<[AtomicU8]>,
    losses: Mutex<Vec<Loss>>,
}

impl Pieces {
    pub(super) fn new(size: usize) -> Pieces {
        Pieces { state: (0..size / PIECE).map(|_| AtomicU8::new(0)).collect(), losses: Mutex::new(Vec::new()) }
    }

    fn lose(&self, base: usize, k: usize, why: Why, at: usize) {
        let write = matches!(why, Why::Gpu | Why::Cpu);
        let next = if matches!(why, Why::ReadBuffer | Why::Buffer | Why::Reach | Why::Texture) { LEFT } else { 0 };
        let swap = |from, to| self.state[k].compare_exchange(from, to, Ordering::SeqCst, Ordering::SeqCst).is_ok();
        let later = !swap(HELD, next);
        if later && !(write && swap(LEFT, 0)) {
            return;
        }
        self.losses.lock().unwrap_or_else(|e| e.into_inner()).push(Loss { piece: base + k * PIECE, why, at, later });
    }

    /// the pieces with a byte in `[va, va + len)`
    fn of(&self, base: usize, va: usize, len: usize) -> std::ops::Range<usize> {
        let n = self.state.len();
        let to = va.saturating_add(len).saturating_sub(base).div_ceil(PIECE).min(n);
        ((va.max(base) - base) / PIECE).min(to)..to
    }

    fn lose_all(&self, base: usize, va: usize, len: usize, why: Why) {
        for k in self.of(base, va, len) {
            if self.state[k].load(Ordering::SeqCst) != 0 {
                self.lose(base, k, why, va.max(base + k * PIECE));
            }
        }
    }
}

/// `[va, va + len)` was marked with `bits` (the marks are set already).
pub(super) fn marked(m: &Marks, va: usize, len: usize, bits: u8) {
    if len == 0 {
        return;
    }
    let why = match bits {
        b if b & CPU != 0 => Why::Cpu,
        b if b & WRITTEN != 0 => Why::Gpu,
        b if b & WRITABLE != 0 => Why::Buffer,
        _ => Why::ReadBuffer,
    };
    m.pieces.lose_all(m.base, va, len, why);
    if bits & ROOT != 0 {
        m.pieces.lose_all(m.base, va.saturating_add(len), REACH, Why::Reach);
    }
}

/// The block `[va, va + len)` is given back.
pub(super) fn gone(m: &Marks, va: usize, len: usize) {
    for k in m.pieces.of(m.base, va, len) {
        m.pieces.lose(m.base, k, Why::Block, va);
        m.pieces.state[k].store(0, Ordering::SeqCst);
    }
}

/// What a scan saw, each sorted, merged and apart.
pub(super) struct Seen<'a> {
    pub(super) title: &'a [(usize, usize)],
    pub(super) zeros: &'a [(usize, usize)],
    pub(super) textures: &'a [(usize, usize)],
}

/// A held piece, as it was when it was taken.
#[derive(Clone, Copy, Debug)]
struct Taken {
    piece: usize,
    block: (usize, usize),
    scan: u64,
    /// not zero at the scan before, with no mark
    doubt: bool,
}

/// The held pieces and what became of the others.
#[derive(Default)]
pub(super) struct Track {
    scans: u64,
    taken: Vec<Taken>,
    peak: usize,
    given: usize,
    again: usize,
    /// every piece held once
    ever: std::collections::BTreeSet<usize>,
    lost: [usize; WHY.len()],
    later: usize,
}

/// The pieces at one scan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Scan {
    pub(super) held: Vec<usize>,
    pub(super) new: usize,
    pub(super) losses: Vec<Loss>,
    /// held but for buffers that only read, for a root view before them, for textures over all of it
    pub(super) but_buffer: usize,
    pub(super) but_reach: usize,
    pub(super) but_texture: usize,
}

/// whether one of `ranges` has all of `[at, at + len)`
pub(super) fn covers(ranges: &[(usize, usize)], at: usize, len: usize) -> bool {
    let k = ranges.partition_point(|r| r.0 <= at);
    k > 0 && at + len <= ranges[k - 1].0 + ranges[k - 1].1
}

impl Track {
    /// A scan of all windows: takes the pieces that are free now, and gives up those that are not.
    pub(super) fn scan(&mut self, marks: &[Marks], seen: &Seen, block_of: &dyn Fn(usize) -> Option<(usize, usize)>) -> Scan {
        self.scans += 1;
        let mut out = Scan::default();
        let mut taken = std::mem::take(&mut self.taken);
        for m in marks {
            for (k, state) in m.pieces.state.iter().enumerate() {
                let at = m.base + k * PIECE;
                let bits = || m.of(at, PIECE).iter().fold(0, |a, p| a | p.load(Ordering::SeqCst));
                let from = at.saturating_sub(REACH).max(m.base);
                let reached = || m.of(from, at - from).iter().any(|p| p.load(Ordering::SeqCst) & ROOT != 0);
                let was = taken.iter().position(|t| t.piece == at).map(|i| taken.swap_remove(i));
                let block = block_of(at).filter(|b| at + PIECE <= b.0 + b.1 && covers(seen.title, at, PIECE));
                let zero = covers(seen.zeros, at, PIECE);
                let texture = covers(seen.textures, at, PIECE);
                // (one lost to a mark since the last scan is not held any more)
                if let Some(t) = was.filter(|_| state.load(Ordering::SeqCst) == HELD) {
                    if block != Some(t.block) {
                        m.pieces.lose(m.base, k, Why::Block, at);
                    } else if !texture {
                        m.pieces.lose(m.base, k, Why::Texture, at);
                    } else if !zero && t.doubt {
                        m.pieces.lose(m.base, k, Why::Unknown, at);
                    } else {
                        self.taken.push(Taken { doubt: !zero, ..t });
                    }
                    continue;
                }
                let Some(block) = block.filter(|_| zero) else { continue };
                match (bits(), reached(), texture) {
                    (0, false, true) => {
                        state.store(HELD, Ordering::SeqCst);
                        // (a mark set meanwhile did not see the piece held)
                        if bits() != 0 || reached() {
                            state.store(0, Ordering::SeqCst);
                            continue;
                        }
                        self.taken.push(Taken { piece: at, block, scan: self.scans, doubt: false });
                        self.given += 1;
                        self.again += usize::from(!self.ever.insert(at));
                        out.new += 1;
                    }
                    (BUFFER, false, true) => out.but_buffer += 1,
                    (0, true, true) => out.but_reach += 1,
                    (0, false, false) => out.but_texture += 1,
                    _ => {}
                }
            }
            out.losses.append(&mut m.pieces.losses.lock().unwrap_or_else(|e| e.into_inner()));
        }
        for l in &out.losses {
            if l.later {
                self.later += 1;
            } else {
                self.lost[l.why as usize] += 1;
            }
        }
        out.held = self.taken.iter().map(|t| t.piece).collect();
        self.peak = self.peak.max(out.held.len());
        out
    }

    pub(super) fn lines(&self, s: &Scan) -> Vec<String> {
        let mb = |pieces: usize| pieces * (PIECE >> 20);
        let lost: Vec<String> = self.lost.iter().zip(WHY).filter(|l| *l.0 != 0).map(|(&n, why)| format!("{why} {}", mb(n))).collect();
        let doubt = self.taken.iter().filter(|t| t.doubt).count();
        let first = self.taken.iter().filter(|t| t.scan == 1).count();
        let mut out = vec![
            format!(
                "pieces under textures nothing needs: {} MB held ({} new, {} since the first scan, {} not zero now), at most {}; in all {} MB taken ({} once more), lost to: {}; written after a loss that was no write {}; free but for a buffer for reading {}, a root view before it {}, a texture {}",
                mb(s.held.len()),
                mb(s.new),
                mb(first),
                mb(doubt),
                mb(self.peak),
                mb(self.given),
                mb(self.again),
                if lost.is_empty() { "nothing".into() } else { lost.join(", ") },
                mb(self.later),
                mb(s.but_buffer),
                mb(s.but_reach),
                mb(s.but_texture)
            ),
            format!(
                "writers of an unknown reach so far: {} stream output targets, {} acceleration structure builds and copies, {} command signatures with a view that writes",
                STREAM_OUT.load(Ordering::Relaxed),
                STRUCTURES.load(Ordering::Relaxed),
                SIGNATURES.load(Ordering::Relaxed)
            ),
        ];
        for l in s.losses.iter().take(48) {
            let then = if l.later { "written later" } else { "lost" };
            out.push(format!("piece {:#x} {then}: {} at {:#x}", l.piece, WHY[l.why as usize], l.at));
        }
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for &p in &s.held {
            super::super::push_coalesced_range(&mut runs, p, PIECE);
        }
        let runs: Vec<String> = runs.iter().map(|r| format!("{:x}+{}", r.0, r.1 >> 20)).collect();
        out.push(format!("pieces held, address+MB: {}", runs.join(" ")));
        out
    }
}

/// Writers whose addresses the marks may miss, to see whether a title has them at all.
pub(super) static STREAM_OUT: AtomicU64 = AtomicU64::new(0);
pub(super) static STRUCTURES: AtomicU64 = AtomicU64::new(0);
pub(super) static SIGNATURES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests;

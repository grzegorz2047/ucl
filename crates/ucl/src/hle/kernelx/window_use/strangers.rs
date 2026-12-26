//! Diagnostic (`UCL_TRACE_STRANGE_WRITES=1`, default off): the title's memory in the coherent windows that
//! changed although nothing is known to have written there: a stray write of the GPU.
//!
//! A store of the CPU is in the write watch, or was reported here by the look that took it from
//! there. What the GPU is to write is marked (`super::mark`). A thread goes round the title's blocks
//! and keeps a hash of every 256 bytes of what is not marked. It takes the write watch as it goes
//! (and hands the pages to the next refresh), or memory no texture is in would count as written for
//! good after the first store. A change with no store known in between is looked at again one round
//! later, before it is told: a look may have taken a page and be about to report it.
//!
//! Not seen are writes to marked pages, and to a page the CPU writes in every round.

use super::{Marks, PAGE, PIECE, ROOT, WRITABLE, WRITTEN};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;

/// What is compared as one: the host's page on the console, where a store may open all of it and
/// name 4 KiB.
pub(super) const GROUP: usize = 0x4000;
const PART: usize = 256;
const PARTS: usize = GROUP / PART;
/// How many are told in full: of those with a root view that writes less than `NEAR` before them (how
/// far it writes is not known, so it may have been that), and of the others.
const TOLD: usize = 200;
const NEAR: usize = 16 << 20;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_TRACE_STRANGE_WRITES").is_ok_and(|v| v.trim() == "1"))
}

/// How often each group of a window was reported as written by the CPU, or changed hands.
pub(super) struct Stamps(Box<[AtomicU32]>);

impl Stamps {
    pub(super) fn new(size: usize, on: bool) -> Stamps {
        Stamps((0..if on { size.div_ceil(GROUP) } else { 0 }).map(|_| AtomicU32::new(0)).collect())
    }

    fn get(&self, g: usize) -> u32 {
        self.0[g].load(Ordering::SeqCst)
    }
}

/// `[va, va + len)` was written by the CPU, or is another block now.
pub(super) fn known(m: &Marks, va: usize, len: usize) {
    let end = va.saturating_add(len);
    if m.stamps.0.is_empty() || len == 0 || end <= m.base {
        return;
    }
    let first = (va.max(m.base) - m.base) / GROUP;
    let last = (end - m.base).div_ceil(GROUP).min(m.stamps.0.len());
    for s in m.stamps.0.get(first..last).unwrap_or_default() {
        s.fetch_add(1, Ordering::SeqCst);
    }
}

pub(super) trait Watched {
    /// The pages the CPU wrote since the last take, which are reported by `known` before this
    /// returns. None: cannot be told.
    fn take(&self, at: usize, len: usize) -> Option<Vec<usize>>;
    /// The same, and they stay in the watch.
    fn peek(&self, at: usize, len: usize) -> Option<Vec<usize>>;
    /// The bytes, if they can be read.
    fn read(&self, at: usize, len: usize) -> Option<&[u8]>;
}

struct Kept {
    stamp: u32,
    parts: [u32; PARTS],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Change {
    pub(super) at: usize,
    /// which parts of 256 bytes changed
    pub(super) parts: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Counts {
    /// groups compared with what they were, and were the same or not
    pub(super) compared: usize,
    /// groups seen anew: the CPU wrote them, or the first time
    pub(super) anew: usize,
    /// groups left out, for the GPU may write there
    pub(super) marked: usize,
    /// groups being written just now
    pub(super) busy: usize,
}

#[derive(Default)]
pub(super) struct Round {
    kept: HashMap<usize, Kept>,
    /// changed in the round before, with the stamp they had
    waiting: HashMap<usize, (u32, u64)>,
    pub(super) counts: Counts,
}

fn hash(part: &[u8]) -> u32 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    for w in part.chunks_exact(8) {
        h = (h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 32;
    }
    h as u32 ^ (h >> 32) as u32
}

impl Round {
    /// Look at the whole groups of `[at, at + len)`, which is in the window `m` and the title's.
    /// What changed a round ago, and still has no store known, comes back.
    pub(super) fn look(&mut self, mem: &dyn Watched, m: &Marks, at: usize, len: usize) -> Vec<Change> {
        let mut out = Vec::new();
        let (from, end) = (at.next_multiple_of(GROUP), (at + len) / GROUP * GROUP);
        if from >= end || mem.take(from, end - from).is_none() {
            return out;
        }
        let mut seen = Vec::new();
        for a in (from..end).step_by(GROUP) {
            let marks = m.of(a, GROUP)[0].load(Ordering::SeqCst);
            if marks & (WRITABLE | WRITTEN) != 0 {
                self.counts.marked += 1;
                self.kept.remove(&a);
                self.waiting.remove(&a);
                continue;
            }
            let stamp = m.stamps.get((a - m.base) / GROUP);
            let Some(bytes) = mem.read(a, GROUP) else { continue };
            let mut parts = [0u32; PARTS];
            parts.iter_mut().zip(bytes.chunks_exact(PART)).for_each(|(h, b)| *h = hash(b));
            seen.push((a, Kept { stamp, parts }));
        }
        // (a store while it was read: what was read is of no use)
        let Some(busy) = mem.peek(from, end - from) else { return out };
        let busy: std::collections::HashSet<usize> = busy.iter().map(|p| p / GROUP * GROUP).collect();
        for (a, new) in seen {
            let now = m.stamps.get((a - m.base) / GROUP);
            if busy.contains(&a) || now != new.stamp || m.of(a, GROUP)[0].load(Ordering::SeqCst) & (WRITABLE | WRITTEN) != 0 {
                self.counts.busy += 1;
                self.kept.remove(&a);
                self.waiting.remove(&a);
                continue;
            }
            if let Some((stamp, parts)) = self.waiting.remove(&a) {
                if stamp == now {
                    out.push(Change { at: a, parts });
                }
            }
            match self.kept.get(&a) {
                Some(old) if old.stamp == now => {
                    self.counts.compared += 1;
                    let parts = (0..PARTS).filter(|&i| old.parts[i] != new.parts[i]).fold(0u64, |b, i| b | 1 << i);
                    if parts != 0 {
                        self.waiting.insert(a, (now, parts));
                    }
                }
                _ => self.counts.anew += 1,
            }
            self.kept.insert(a, new);
        }
        out
    }

    /// Forget what is no longer in `title`.
    fn keep(&mut self, title: &[(usize, usize)]) {
        let inside = |a: usize| title.partition_point(|b| b.0 <= a).checked_sub(1).is_some_and(|i| a + GROUP <= title[i].0 + title[i].1);
        self.kept.retain(|&a, _| inside(a));
        self.waiting.retain(|&a, _| inside(a));
    }
}

struct Wine;

impl Watched for Wine {
    fn take(&self, at: usize, len: usize) -> Option<Vec<usize>> {
        unsafe { crate::hle::d3d12x::title_textures::take_written_for_all(at, len) }
    }

    fn peek(&self, at: usize, len: usize) -> Option<Vec<usize>> {
        unsafe { crate::hle::d3d12x::title_textures::written_still(at, len) }
    }

    fn read(&self, at: usize, len: usize) -> Option<&[u8]> {
        use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
        let mut i: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe { VirtualQuery(at as *const _, &mut i, std::mem::size_of_val(&i)) };
        let whole = i.BaseAddress as usize + i.RegionSize >= at + len;
        (got != 0 && i.State == MEM_COMMIT && whole && super::super::virtual_mem::is_readable_protect(i.Protect)).then(|| unsafe { std::slice::from_raw_parts(at as *const u8, len) })
    }
}

/// The nearest root view that writes, at most `far` below `at` (its page of 64 KiB).
fn root_below(m: &Marks, at: usize, far: usize) -> Option<usize> {
    let from = at.saturating_sub(far).max(m.base);
    let pages = m.of(from, at + 1 - from);
    pages.iter().rposition(|p| p.load(Ordering::Relaxed) & ROOT != 0).map(|i| ((from - m.base) / PAGE + i) * PAGE + m.base)
}

fn tell(m: &Marks, c: &Change, n: usize, block: Option<&(usize, usize)>) {
    crate::xlog_warn!(
        "strange write #{n}: {:#x} changed in parts {:#018x} of 256 bytes, no store of the CPU and no GPU write known; block {:x?}, marks {:#x}, nearest writing root view {:x?}",
        c.at,
        c.parts,
        block,
        m.of(c.at, 1)[0].load(Ordering::Relaxed),
        root_below(m, c.at, 64 << 20)
    );
    let Some(bytes) = Wine.read(c.at, GROUP) else { return };
    for i in (0..PARTS).filter(|i| c.parts >> i & 1 != 0).take(2) {
        let words: Vec<String> = bytes[i * PART..(i + 1) * PART].chunks_exact(4).map(|w| format!("{:08x}", u32::from_le_bytes(w.try_into().unwrap()))).collect();
        crate::xlog_warn!("strange write #{n}: now at {:#x}: {}", c.at + i * PART, words.join(" "));
    }
}

/// Go round from now on, if asked for: a piece of 2 MiB every 10 ms.
pub(crate) fn start() {
    if !on() {
        return;
    }
    let run = || {
        let (mut round, mut told) = (Round::default(), [0usize; 2]);
        for n in 1u64.. {
            let begun = std::time::Instant::now();
            let title = super::super::title_coherent_ranges();
            round.keep(&title);
            round.counts = Counts::default();
            let before = told;
            for block in &title {
                for m in super::marks() {
                    let (from, end) = (block.0.max(m.base), (block.0 + block.1).min(m.base + m.pages.len() * PAGE));
                    let mut at = from;
                    while at < end {
                        let to = ((at / PIECE + 1) * PIECE).min(end);
                        for c in round.look(&Wine, m, at, to - at) {
                            let near = usize::from(root_below(m, c.at, NEAR).is_some());
                            told[near] += 1;
                            if told[near] <= TOLD {
                                tell(m, &c, told[0] + told[1], Some(block));
                            }
                        }
                        at = to;
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                }
            }
            if n <= 3 || n % 4 == 0 || told != before {
                let c = round.counts;
                let mb = |groups: usize| groups * GROUP >> 20;
                crate::xlog_info!(
                    "strange writes, round {n} ({} ms): {} MB compared, {} MB seen anew, {} MB the GPU may write, {} MB being written; {} found so far, and {} less than 16 MB after a writing root view",
                    begun.elapsed().as_millis(), mb(c.compared), mb(c.anew), mb(c.marked), mb(c.busy), told[0], told[1]
                );
                crate::log::flush();
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    };
    match std::thread::Builder::new().name("ucl-strange-writes".into()).spawn(run) {
        Ok(_) => crate::xlog_info!("strange writes: looked for"),
        Err(e) => crate::xlog_warn!("strange writes: no thread: {e}"),
    }
}

#[cfg(test)]
mod tests;

//! `UCL_DRIVER_REMOVAL_DUMP=1`: the last `LEN` lists submitted on the sparse queue (the upload
//! slots' `sparse::State::submit_slot` and the readbacks' `readback_ranges_with`; not the zero
//! heap's one list at its start), printed when D3D12 removes the device: by the removal's debug
//! print (`removal_dump`, the "Removing Device" hook) and by the device-removed report.
//!
//! The NVIDIA user-mode driver removes the device on its own inside one of these submits. A record
//! is written before its ExecuteCommandLists, so the submit the driver stops in is the newest one.
//! Each says who submitted (zeros, dirty, readback, other), the fence value it signals, what its
//! list holds (copies, scatter dispatches, bytes, the windows and the range it writes, or reads
//! for a readback, its 64 KiB tiles) and how many of those tiles had a mapping update
//! (UpdateTileMappings on the sparse queue: map, unmap, the pending commits sent just before the
//! list) the fence did not yet cover when the list went, with the tiles mapped since the previous
//! recorded submit and all tiles of updates the GPU was not known to be done with.
//!
//! One writer at a time in the program: `submit_slot` runs under the sparse state's lock. Tests
//! may have several states, so a record's place is taken with an atomic and each record has a
//! stamp, as in a sequence lock. The reader takes no lock: it runs inside D3D12's debug print on a
//! thread that may hold the state's lock. The records are atomics in a static, so the minidump's
//! data segments hold them too. Off: one load per submit and per tile mapping call.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{fence, AtomicU64, Ordering};

/// records kept
pub(crate) const LEN: usize = 128;
/// a tile of the sparse windows (`sparse::TILE`)
const TILE: usize = 0x1_0000;
/// window bases kept in a record
const BASES: usize = 4;
/// words of a record after its stamp
const WORDS: usize = 13 + BASES;
/// `Record::unfinished` when the state could not tell
pub(crate) const UNKNOWN: u64 = u64::MAX;
/// `Record::slot` of a list that is not an upload slot's
pub(crate) const NO_SLOT: u16 = u16::MAX;

/// Whether the switch is on (one load).
#[inline]
pub(crate) fn on() -> bool {
    crate::eh::driver_exceptions::removal_dump::on()
}

/// Who submitted the list.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// `upload_zeros`
    Zeros = 1,
    /// `upload_dirty` (and `_with_timeout`), through `submit_dirty_batch`
    Dirty = 2,
    /// anything else (`refresh_poison`)
    Other = 3,
    /// `readback_ranges_with`: copies out of the windows (its ranges are the ones it reads)
    Readback = 4,
}

impl Kind {
    fn name(code: u8) -> &'static str {
        match code {
            1 => "zeros",
            2 => "dirty",
            3 => "other",
            4 => "readback",
            _ => "?",
        }
    }
}

/// One submit.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub(crate) struct Record {
    /// the submit's number in the ring (set by `Ring::push`)
    pub serial: u64,
    /// uptime in seconds
    pub at: f64,
    pub thread: u32,
    /// `Kind` as a number
    pub kind: u8,
    pub slot: u16,
    /// the fence value the submit signals
    pub fence: u64,
    pub copies: u32,
    pub dispatches: u32,
    pub bytes: u64,
    pub sum: Summary,
    /// tiles whose mapping was sent since the previous recorded submit, all of them
    pub remapped: u64,
    /// tiles of mapping updates the GPU was not known to be done with (`UNKNOWN`: no answer)
    pub unfinished: u64,
}

/// What a list writes (`summarize`).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Summary {
    /// distinct windows
    pub windows: u32,
    /// the first `BASES` of them, lowest first
    pub bases: [u64; BASES],
    /// lowest address written, and the end of the highest (0, 0: none)
    pub lo: u64,
    pub hi: u64,
    /// distinct 64 KiB tiles written
    pub tiles: u64,
    /// those with a mapping update the fence did not cover yet when the list was submitted
    pub changed: u64,
}

fn encode(r: &Record) -> [u64; WORDS] {
    let s = &r.sum;
    let mut w = [0u64; WORDS];
    w[0] = r.at.to_bits();
    w[1] = r.thread as u64 | (r.kind as u64) << 32 | (r.slot as u64) << 40;
    w[2] = r.fence;
    w[3] = r.copies as u64 | (r.dispatches as u64) << 32;
    w[4] = r.bytes;
    w[5] = s.windows as u64;
    w[6] = s.lo;
    w[7] = s.hi;
    w[8] = s.tiles;
    w[9] = s.changed;
    w[10] = r.remapped;
    w[11] = r.unfinished;
    w[12] = 0;
    w[13..].copy_from_slice(&s.bases);
    w
}

fn decode(serial: u64, w: &[u64; WORDS]) -> Record {
    let mut bases = [0u64; BASES];
    bases.copy_from_slice(&w[13..]);
    Record {
        serial,
        at: f64::from_bits(w[0]),
        thread: w[1] as u32,
        kind: (w[1] >> 32) as u8,
        slot: (w[1] >> 40) as u16,
        fence: w[2],
        copies: w[3] as u32,
        dispatches: (w[3] >> 32) as u32,
        bytes: w[4],
        sum: Summary { windows: w[5] as u32, bases, lo: w[6], hi: w[7], tiles: w[8], changed: w[9] },
        remapped: w[10],
        unfinished: w[11],
    }
}

/// `LEN` records, each a stamp (0: being written, else its serial + 1) and its words.
pub(crate) struct Ring {
    head: AtomicU64,
    recs: [[AtomicU64; WORDS + 1]; LEN],
}

impl Ring {
    pub(crate) const fn new() -> Self {
        Ring { head: AtomicU64::new(0), recs: [const { [const { AtomicU64::new(0) }; WORDS + 1] }; LEN] }
    }

    /// Adds `r` in place of the oldest; its serial.
    pub(crate) fn push(&self, r: &Record) -> u64 {
        let n = self.head.fetch_add(1, Ordering::AcqRel);
        let rec = &self.recs[(n % LEN as u64) as usize];
        rec[0].store(0, Ordering::Relaxed);
        fence(Ordering::Release);
        for (slot, v) in rec[1..].iter().zip(encode(r)) {
            slot.store(v, Ordering::Relaxed);
        }
        rec[0].store(n + 1, Ordering::Release);
        n
    }

    /// Submits recorded so far.
    pub(crate) fn count(&self) -> u64 {
        self.head.load(Ordering::Acquire)
    }

    /// The whole records, oldest first (one being written is left out).
    pub(crate) fn records(&self) -> Vec<Record> {
        let mut out = Vec::with_capacity(LEN);
        for rec in &self.recs {
            let s1 = rec[0].load(Ordering::Acquire);
            if s1 == 0 {
                continue;
            }
            let mut w = [0u64; WORDS];
            for (v, slot) in w.iter_mut().zip(&rec[1..]) {
                *v = slot.load(Ordering::Relaxed);
            }
            fence(Ordering::Acquire);
            if rec[0].load(Ordering::Relaxed) == s1 {
                out.push(decode(s1 - 1, &w));
            }
        }
        out.sort_unstable_by_key(|r| r.serial);
        out
    }
}

static RING: Ring = Ring::new();

/// `submit_slot`'s record (nothing with the switch off).
pub(crate) fn record(r: &Record) {
    if on() {
        RING.push(r);
    }
}

/// One line for a record.
pub(crate) fn line(r: &Record) -> String {
    let s = &r.sum;
    let shown = (s.windows as usize).min(BASES);
    let bases = s.bases[..shown].iter().map(|b| format!("{b:#x}")).collect::<Vec<_>>().join(" ");
    let more = if s.windows as usize > BASES { " ..." } else { "" };
    let unfinished = if r.unfinished == UNKNOWN { "?".to_string() } else { r.unfinished.to_string() };
    let slot = if r.slot == NO_SLOT { "-".to_string() } else { r.slot.to_string() };
    format!(
        "#{} {:.3} s thread {} {} slot {slot} fence {}: {} copies, {} dispatches, {} bytes; {} windows [{bases}{more}]; [{:#x}, {:#x}): {} tiles, {} with a mapping not known done ({} tiles remapped since the last submit), {unfinished} mapped tiles not known done in all",
        r.serial,
        r.at,
        r.thread,
        Kind::name(r.kind),
        r.fence,
        r.copies,
        r.dispatches,
        r.bytes,
        s.windows,
        s.lo,
        s.hi,
        s.tiles,
        s.changed,
        r.remapped,
    )
}

/// The header and a line per record, oldest first.
pub(crate) fn report(ring: &Ring, why: &str) -> Vec<String> {
    let recs = ring.records();
    let mut out = Vec::with_capacity(recs.len() + 1);
    out.push(format!(
        "UCL_DRIVER_REMOVAL_DUMP: sparse queue submits (uploads, readbacks) at {why}: the last {} of {} (oldest first; the newest is the one in ExecuteCommandLists if D3D12 stopped in one of these; 'with a mapping not known done': tiles of the list whose mapping update the fence had not covered when it went)",
        recs.len(),
        ring.count()
    ));
    out.extend(recs.iter().map(line));
    out
}

/// The ring into the log, for `why`. Called on the thread D3D12 removes the device on, from inside
/// its debug print (a vectored exception handler), and from the device-removed report: it takes
/// no lock (the log's own aside).
pub(crate) fn log_report(why: &str) {
    if !on() {
        return;
    }
    for l in report(&RING, why) {
        crate::xlog_error!("{l}");
    }
}

/// A range a list writes: window base, start, end.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Dst {
    pub window: usize,
    pub start: usize,
    pub end: usize,
}

/// What an upload slot's open list holds, counted as it is recorded (only with the switch on;
/// the vector is kept between submits, so nothing is allocated once it is big enough).
#[derive(Default, Debug)]
pub(crate) struct Tally {
    pub copies: u32,
    pub dispatches: u32,
    pub bytes: u64,
    pub dst: Vec<Dst>,
}

impl Tally {
    pub(crate) fn clear(&mut self) {
        self.copies = 0;
        self.dispatches = 0;
        self.bytes = 0;
        self.dst.clear();
    }

    /// A copy of `len` bytes to `va` in the window at `window`.
    #[inline]
    pub(crate) fn copy(&mut self, window: usize, va: usize, len: usize) {
        self.copies += 1;
        self.write(window, va, len);
    }

    /// A copy to something other than a window (`refresh_poison`).
    pub(crate) fn copy_elsewhere(&mut self, len: usize) {
        self.copies += 1;
        self.bytes += len as u64;
    }

    /// A scatter dispatch; its runs are `write`s.
    pub(crate) fn dispatch(&mut self) {
        self.dispatches += 1;
    }

    /// `len` bytes written at `va` in the window at `window` (joined to the last range when it
    /// follows it).
    #[inline]
    pub(crate) fn write(&mut self, window: usize, va: usize, len: usize) {
        self.bytes += len as u64;
        if len == 0 {
            return;
        }
        match self.dst.last_mut() {
            Some(d) if d.window == window && d.end == va => d.end = va + len,
            _ => self.dst.push(Dst { window, start: va, end: va + len }),
        }
    }
}

/// What the ranges `dst` write: windows, extent, distinct tiles and how many of them `changed`
/// says had their mapping changed. Sorts `dst`. The windows are disjoint, so sorted ranges of one
/// window are together.
pub(crate) fn summarize(dst: &mut [Dst], changed: impl Fn(usize) -> bool) -> Summary {
    let mut s = Summary::default();
    if dst.is_empty() {
        return s;
    }
    dst.sort_unstable_by_key(|d| (d.start, d.end));
    s.lo = dst[0].start as u64;
    let mut last_window = None;
    // the first tile not counted yet
    let mut next = 0usize;
    let mut started = false;
    for d in dst.iter() {
        s.hi = s.hi.max(d.end as u64);
        if last_window != Some(d.window) {
            last_window = Some(d.window);
            if (s.windows as usize) < BASES {
                s.bases[s.windows as usize] = d.window as u64;
            }
            s.windows += 1;
        }
        if d.end <= d.start {
            continue;
        }
        let first = d.start / TILE;
        let last = (d.end - 1) / TILE;
        let from = if started { first.max(next) } else { first };
        for t in from..=last {
            s.tiles += 1;
            if changed(t * TILE) {
                s.changed += 1;
            }
        }
        if !started || last + 1 > next {
            next = last + 1;
        }
        started = true;
    }
    s
}

/// The sparse state's tile mapping changes (only with the switch on): the tiles whose update the
/// GPU may not be done with, and how many were sent since its previous recorded submit.
#[derive(Default, Debug)]
pub(crate) struct Remaps {
    /// tile addresses mapped or unmapped, with the fence value that covers their last update;
    /// dropped once the fence is past it (`unfinished`)
    pub changed: HashMap<usize, u64>,
    /// tiles of all calls since the previous recorded submit (also the whole windows
    /// `UCL_VIEW_POISON` maps, not in `changed`)
    pub all: u64,
    /// (the fence value that covers the updates, their tiles), oldest first
    unfinished: VecDeque<(u64, u64)>,
}

impl Remaps {
    /// Tiles `tiles` sent to the queue, done once the fence reaches `covered_by` (the next value
    /// signalled on the same queue).
    pub(crate) fn note(&mut self, tiles: impl Iterator<Item = usize>, covered_by: u64) {
        let mut n = 0u64;
        for t in tiles {
            let v = self.changed.entry(t & !(TILE - 1)).or_insert(covered_by);
            *v = (*v).max(covered_by);
            n += 1;
        }
        self.note_count(n, covered_by);
    }

    /// `n` tiles sent that are not kept one by one.
    pub(crate) fn note_count(&mut self, n: u64, covered_by: u64) {
        if n == 0 {
            return;
        }
        self.all += n;
        match self.unfinished.back_mut() {
            Some((v, k)) if *v == covered_by => *k += n,
            _ => self.unfinished.push_back((covered_by, n)),
        }
    }

    /// The tiles of updates the fence, at `completed`, does not cover yet; `changed` keeps only
    /// those.
    pub(crate) fn unfinished(&mut self, completed: u64) -> u64 {
        while self.unfinished.front().is_some_and(|&(v, _)| v <= completed) {
            self.unfinished.pop_front();
        }
        self.changed.retain(|_, v| *v > completed);
        self.unfinished.iter().map(|&(_, k)| k).sum()
    }

    /// After a submit: `all` counts from here on (`changed` stays until the fence covers it).
    pub(crate) fn restart(&mut self) {
        self.all = 0;
    }
}

#[cfg(test)]
mod tests;

//! View windows mapped in 64 MiB parts, on request (`UCL_VIEW_PARTS=1`, Wine on the PS5 only).
//!
//! The driver backs all of a sparse buffer with zeros when it is made, which costs a CPU and a
//! GPU page table for every 2 MiB, although a title uses a fraction of a view window. Here the
//! window's buffer is handed back as a mere reservation right after it was made (ADOPT), and a
//! part of it is mapped when the first address in it is needed (PREPARE).
//!
//! The PS5's GPU does not survive an access to a part that is not ready. So
//!  - a tile gets memory or a page view, and an address goes to the GPU, after `ensure` only;
//!  - shaders look at the ready mask before each access (`recomp::PART_GUARD`); a part's bit is
//!    set once the part is mapped, and never cleared while the window lives;
//!  - part 0 is mapped before any other (`FALLBACK`): a guarded access that may not be made
//!    still reads address 0 of its window, and only its result is left out.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::gpu::recomp::{GUARDED_FIRST, GUARDED_WINDOWS};

const WINDOWS: usize = GUARDED_WINDOWS as usize;
const PART_SHIFT: u32 = 26;
pub(super) const PART: usize = 1 << PART_SHIFT;
const TILE: usize = super::page_view::VIEW_TILE;
/// How long a part the kernel had no memory for is not asked for again.
const RETRY: Duration = Duration::from_millis(100);

/// The part a guarded access goes to when the one it wants is not ready.
const FALLBACK: u64 = 1;

/// What the driver answers (`radv_ps5_parts_result`).
pub(super) const OK: i32 = 0;
pub(super) const UNSUPPORTED: i32 = -1;
pub(super) const NO_MEMORY: i32 = -4;

/// The driver's calls (`page_view::WinePartMaker`). `va` and `bytes` are the buffer's own. `Err`:
/// the call did not get through, or nobody can tell.
pub(super) trait PartMaker: Send + Sync {
    /// Whether Wine and the driver have all this, in the version meant here.
    fn there(&self) -> Result<(), i32>;
    fn id(&self, va: u64, bytes: usize) -> Result<u64, i32>;
    fn adopt(&self, va: u64, bytes: usize, id: u64) -> Result<i32, i32>;
    fn prepare(&self, va: u64, bytes: usize, id: u64, part: u32) -> Result<i32, i32>;
}

/// What became of a new window buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Taken {
    /// Mapped in parts from here on.
    Parts,
    /// As the driver made it: all of it may be accessed.
    Whole,
    /// Nobody knows what is mapped: the buffer must not be used.
    Unusable,
}

/// What is known of a window's buffer (`Slot::state`). Only `WHOLE` and `PARTS` may be accessed.
const CLOSED: u8 = 0;
const WHOLE: u8 = 1;
const PARTS: u8 = 2;

/// A guarded window, for readers without the lock. `base` is 0 until its first buffer comes and
/// stays then; `state` is written last.
#[derive(Default)]
struct Slot {
    state: AtomicU8,
    base: AtomicUsize,
    size: AtomicUsize,
    va: AtomicU64,
    id: AtomicU64,
    /// The parts that are mapped, told only once the shaders' masks have them (`Own::mapped`):
    /// who finds a bit here may submit at once.
    ready: AtomicU64,
}

struct Own {
    /// The driver finds the range by address: the buffer has to be alive for every call.
    _res: ID3D12Resource,
    /// The parts that are mapped, as the masks tell the shaders.
    mapped: u64,
    /// When a part that was refused may be asked for again: each for itself, one that does not
    /// come keeps no other waiting.
    retry_at: [Option<Instant>; 64],
    /// A part that was refused has come since `take_due`.
    came: bool,
    /// The driver does not know the range any more, or gave no answer that makes sense.
    dead: bool,
}

#[derive(Default)]
struct Inner {
    own: [Option<Own>; WINDOWS],
    /// The buffer each window has (`take`), to tell which one is given back.
    raw: [usize; WINDOWS],
    /// The ready masks shaders read, mapped for the life of the process, and which of the
    /// guarded windows are view windows.
    masks: Vec<(usize, [bool; WINDOWS])>,
    failures: u64,
}

/// What is timed (`ViewParts::note_time`): the driver mapping a part, a call to Wine for page
/// views, and one hold of `sparse::STATE`, which may have any number of the other two in it.
#[derive(Clone, Copy, Debug)]
pub(super) enum Took {
    Part,
    Views,
    State,
}

pub(super) struct ViewParts {
    maker: Box<dyn PartMaker>,
    slots: [Slot; WINDOWS],
    inner: Mutex<Inner>,
    /// The longest of each (`Took`), in microseconds.
    longest: [AtomicU64; 3],
}

/// Whether it is time to ask again for what a part was refused for: once in `RETRY`.
pub(super) fn retry_due(last: &Mutex<Option<Instant>>, now: Instant) -> bool {
    let mut last = last.lock().unwrap_or_else(|e| e.into_inner());
    let due = last.is_none_or(|t| now.saturating_duration_since(t) >= RETRY);
    if due {
        *last = Some(now);
    }
    due
}

/// The parts that have to be ready for `len` bytes at `off`: those they lie in, and the one
/// before when they start in a part's first tile. The driver binds that tile only then, because
/// an access to the part before may run over into it.
fn parts_of(off: usize, len: usize) -> u64 {
    let (first, last) = (off >> PART_SHIFT, (off + len - 1) >> PART_SHIFT);
    let first = if off % PART < TILE { first.saturating_sub(1) } else { first };
    debug_assert!(last < 64);
    (u64::MAX >> (63 - (last - first) as u32)) << first
}

impl ViewParts {
    pub(super) fn new(maker: Box<dyn PartMaker>) -> Self {
        Self { maker, slots: Default::default(), inner: Mutex::default(), longest: Default::default() }
    }

    /// Says so when something took longer than ever before.
    pub(super) fn note_time(&self, what: Took, took: Duration) {
        let us = took.as_micros() as u64;
        if us > self.longest[what as usize].fetch_max(us, Ordering::Relaxed) && us >= 1000 {
            crate::xlog_info!("view parts: {} took {us} us, the longest so far", ["mapping a part", "a call for page views", "a hold of the tiles' lock"][what as usize]);
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The new buffer `res` (`size` bytes) of view window `k` at `base`. To be called before
    /// anyone else can see it. `guarded`: every shader that can reach the window looks at the mask.
    ///
    /// A window that has a buffer mapped in parts keeps it: the GPU may still be at work with the
    /// ready bits and addresses of that one, so another is not to be used. One that has a buffer
    /// mapped as a whole gets another such.
    pub(super) unsafe fn take(&self, k: usize, base: usize, size: usize, res: &ID3D12Resource, guarded: bool) -> Taken {
        let Some(i) = k.checked_sub(GUARDED_FIRST as usize).filter(|&i| i < WINDOWS) else { return Taken::Whole };
        let mut inner = self.lock();
        let s = &self.slots[i];
        let before = s.state.load(Ordering::Acquire);
        if before == PARTS {
            crate::xlog_warn!("view parts: window {k} has a buffer mapped in parts already, another is left out");
            return Taken::Unusable;
        }
        s.size.store(size, Ordering::Relaxed);
        s.base.store(base, Ordering::Release);
        let va = res.GetGPUVirtualAddress();
        let (taken, id, why) = if before == WHOLE || !guarded || size == 0 || size > 64 * PART || base == 0 {
            (Taken::Whole, 0, 0)
        } else {
            match self.maker.id(va, size) {
                // (asking changes nothing)
                Err(e) => (Taken::Whole, 0, e),
                Ok(0) => (Taken::Whole, 0, 0),
                Ok(id) => match self.maker.adopt(va, size, id) {
                    Ok(OK) => (Taken::Parts, id, 0),
                    // (nothing was changed. "In use" is not among these: the driver says so of a
                    // range that is in parts already, too)
                    Ok(e @ (UNSUPPORTED | NO_MEMORY)) => (Taken::Whole, 0, e),
                    Ok(e) | Err(e) => (Taken::Unusable, 0, e),
                },
            }
        };
        match taken {
            Taken::Parts => {
                s.va.store(va, Ordering::Relaxed);
                s.id.store(id, Ordering::Relaxed);
                s.ready.store(0, Ordering::Relaxed);
                s.state.store(PARTS, Ordering::Release);
                inner.own[i] = Some(Own { _res: res.clone(), mapped: 0, retry_at: [None; 64], came: false, dead: false });
                crate::xlog_info!("view parts: window {k} ({} MiB) is mapped in {} parts, on request", size >> 20, size.div_ceil(PART));
            }
            Taken::Whole => {
                s.state.store(WHOLE, Ordering::Release);
                crate::xlog_info!("view parts: window {k} stays mapped as a whole (guarded={guarded}, {why:#x})");
            }
            Taken::Unusable => crate::xlog_warn!("view parts: window {k} is left out, its buffer may have holes ({why:#x})"),
        }
        inner.raw[i] = if taken == Taken::Unusable { 0 } else { res.as_raw() as usize };
        self.write_masks(&inner);
        taken
    }

    /// The buffer `res` of window `k` (`take`) is not used after all, and the GPU has seen nothing
    /// of it: the window has none again.
    pub(super) fn give_back(&self, k: usize, res: &ID3D12Resource) {
        let Some(i) = k.checked_sub(GUARDED_FIRST as usize).filter(|&i| i < WINDOWS) else { return };
        let mut inner = self.lock();
        if inner.raw[i] != res.as_raw() as usize {
            return;
        }
        inner.raw[i] = 0;
        self.slots[i].state.store(CLOSED, Ordering::Release);
        self.slots[i].ready.store(0, Ordering::Release);
        inner.own[i] = None;
        self.write_masks(&inner);
    }

    /// Whether `a` lies in a window mapped in parts: what reads on from there without a known end
    /// may run into a part that is not ready.
    pub(super) fn in_parts(&self, a: usize) -> bool {
        self.slots.iter().any(|s| {
            let base = s.base.load(Ordering::Acquire);
            base != 0 && s.state.load(Ordering::Acquire) != WHOLE && a.checked_sub(base).is_some_and(|off| off < s.size.load(Ordering::Relaxed))
        })
    }

    /// Whether `[a, a + len)` may be bound, shown or handed to the GPU now, after mapping the
    /// parts that takes. Always true outside the guarded windows, never in one whose buffer is not
    /// to be used.
    pub(super) fn ensure(&self, a: usize, len: usize) -> bool {
        self.each(a, len, |i, need| self.prepare(i, need))
    }

    /// Map the first part of the new window `k` at `base`, asking a few times while the kernel has
    /// no memory. `Err`: it is not mapped, and whether it never will be.
    pub(super) fn open_first(&self, k: usize, base: usize) -> Result<(), bool> {
        for again in [true, true, false] {
            if self.ensure(base, 1) {
                return Ok(());
            }
            let i = k.checked_sub(GUARDED_FIRST as usize).filter(|&i| i < WINDOWS);
            if i.is_none_or(|i| self.lock().own[i].as_ref().is_none_or(|o| o.dead)) {
                return Err(true);
            }
            if again {
                std::thread::sleep(RETRY + Duration::from_millis(5));
            }
        }
        Err(false)
    }

    /// `ensure` without mapping anything.
    pub(super) fn is_ready(&self, a: usize, len: usize) -> bool {
        self.each(a, len, |_, _| false)
    }

    fn each(&self, a: usize, len: usize, missing: impl Fn(usize, u64) -> bool) -> bool {
        let mut ok = true;
        for (i, s) in self.slots.iter().enumerate() {
            let base = s.base.load(Ordering::Acquire);
            if base == 0 {
                continue;
            }
            let (lo, hi) = (a.max(base), a.saturating_add(len.max(1)).min(base + s.size.load(Ordering::Relaxed)));
            if lo >= hi {
                continue;
            }
            match s.state.load(Ordering::Acquire) {
                WHOLE => continue,
                PARTS => {}
                _ => {
                    ok = false;
                    continue;
                }
            }
            let need = parts_of(lo - base, hi - lo);
            ok &= s.ready.load(Ordering::Acquire) & need == need || missing(i, need);
        }
        ok
    }

    fn prepare(&self, i: usize, need: u64) -> bool {
        let mut guard = self.lock();
        let inner = &mut *guard;
        let s = &self.slots[i];
        let Some(own) = inner.own[i].as_mut() else { return false };
        // (part 0 before any other: `FALLBACK`)
        let mut missing = (need | FALLBACK) & !s.ready.load(Ordering::Acquire);
        if missing != 0 {
            let now = Instant::now();
            let waits = |part: usize| missing >> part & 1 != 0 && own.retry_at[part].is_some_and(|t| now < t);
            if own.dead || (0..64).any(waits) {
                return false;
            }
        }
        let (va, size, id) = (s.va.load(Ordering::Relaxed), s.size.load(Ordering::Relaxed), s.id.load(Ordering::Relaxed));
        let mut failed = None;
        while missing != 0 {
            let part = missing.trailing_zeros();
            let since = Instant::now();
            let answer = self.maker.prepare(va, size, id, part);
            self.note_time(Took::Part, since.elapsed());
            match answer {
                Ok(OK) => {
                    own.mapped |= 1 << part;
                    own.came |= own.retry_at[part as usize].take().is_some();
                    missing &= missing - 1;
                }
                r => {
                    own.dead = r != Ok(NO_MEMORY);
                    own.retry_at[part as usize] = Some(Instant::now() + RETRY);
                    failed = Some((part, r));
                    break;
                }
            }
        }
        // (what did become ready is told, whatever came after it: the shaders first)
        let mapped = own.mapped;
        self.write_masks(inner);
        s.ready.store(mapped, Ordering::Release);
        let Some((part, r)) = failed else { return true };
        inner.failures += 1;
        if inner.failures.is_power_of_two() {
            let k = i + GUARDED_FIRST as usize;
            crate::xlog_warn!("view parts: part {part} of window {k} could not be mapped ({r:x?}, failure {}): the GPU gets nothing there", inner.failures);
        }
        false
    }

    /// Whether to look again at what waits for a part: one that was refused has come, or may be
    /// asked for again by now. Tells each only once.
    pub(super) fn take_due(&self, now: Instant) -> bool {
        let mut inner = self.lock();
        let mut due = false;
        for own in inner.own.iter_mut().flatten().filter(|o| !o.dead) {
            due |= std::mem::take(&mut own.came);
            for at in own.retry_at.iter_mut().filter(|at| at.is_some_and(|t| t <= now)) {
                *at = None;
                due = true;
            }
        }
        due
    }

    /// The driver's id of the range that has all of `[at, at + bytes)` of the GPU's addresses, or
    /// 0: Wine refuses a view there that names no range or another one.
    pub(super) fn id_at(&self, at: u64, bytes: usize) -> u64 {
        for s in &self.slots {
            if s.state.load(Ordering::Acquire) != PARTS {
                continue;
            }
            let (va, size) = (s.va.load(Ordering::Relaxed), s.size.load(Ordering::Relaxed) as u64);
            if at.checked_sub(va).is_some_and(|off| off < size && bytes as u64 <= size - off) {
                return s.id.load(Ordering::Relaxed);
            }
        }
        0
    }

    /// Keep the ready mask at `mask` (16 bytes the shaders read, mapped for good) up to date from
    /// now on. `views`: which of the guarded windows are view windows.
    pub(super) unsafe fn attach_mask(&self, mask: *mut u32, views: [bool; WINDOWS]) {
        let mut inner = self.lock();
        inner.masks.push((mask as usize, views));
        self.write_masks(&inner);
    }

    /// A window without a buffer yet is closed too: a list the GPU is at when the window comes
    /// must not find it open with nothing ready.
    fn write_masks(&self, inner: &Inner) {
        for &(at, views) in &inner.masks {
            for i in 0..WINDOWS {
                let whole = !views[i] || self.slots[i].state.load(Ordering::Acquire) == WHOLE;
                let bits = if whole { u64::MAX } else { inner.own[i].as_ref().map_or(0, |o| o.mapped) };
                unsafe {
                    AtomicU32::from_ptr((at as *mut u32).add(2 * i)).store(bits as u32, Ordering::Release);
                    AtomicU32::from_ptr((at as *mut u32).add(2 * i + 1)).store((bits >> 32) as u32, Ordering::Release);
                }
            }
        }
        // (upload memory is write-combined; a submit may follow at once)
        unsafe { std::arch::x86_64::_mm_sfence() };
    }

    /// Parts ready and parts in all, of the windows mapped in parts.
    pub(super) fn counts(&self) -> (u32, usize) {
        self.slots.iter().filter(|s| s.state.load(Ordering::Acquire) == PARTS).fold((0, 0), |(r, n), s| {
            (r + s.ready.load(Ordering::Relaxed).count_ones(), n + s.size.load(Ordering::Relaxed).div_ceil(PART))
        })
    }
}

/// Whether to map view windows in parts: asked for, under Wine, with page views and the shaders'
/// guard, and without the switches that bind every tile of a window or keep old ones.
fn wanted(parts: bool, under_wine: bool, view_alias: bool, guard: bool, keep_or_poison: bool) -> bool {
    parts && under_wine && view_alias && guard && !keep_or_poison
}

/// None where Wine or the driver does not have it, or another version: everything is then as with
/// parts off, also what is only kept from the title because of them (`bind::left_out_for_parts`).
pub(super) fn started(maker: Box<dyn PartMaker>) -> Option<Arc<ViewParts>> {
    match maker.there() {
        Ok(()) => Some(Arc::new(ViewParts::new(maker))),
        Err(e) => {
            crate::xlog_warn!("view parts: UCL_VIEW_PARTS is left out, Wine or the driver does not have it ({e:#x})");
            None
        }
    }
}

/// Stands in for Wine and the driver in a test's own process (`workload`).
#[cfg(test)]
static TEST_MAKER: OnceLock<fn() -> Box<dyn PartMaker>> = OnceLock::new();

/// The process's view windows in parts; None (nearly always): every window is mapped as a whole.
/// Settled for good at the first call, which has to come after the device is made
/// (`real::create_device`): Wine finds the driver's functions once it is loaded.
pub(super) fn global() -> Option<&'static Arc<ViewParts>> {
    static GLOBAL: OnceLock<Option<Arc<ViewParts>>> = OnceLock::new();
    GLOBAL
        .get_or_init(|| {
            #[cfg(test)]
            if let Some(maker) = TEST_MAKER.get() {
                return started(maker());
            }
            let on = |name: &str| std::env::var(name).is_ok_and(|v| v.trim() == "1");
            if !on("UCL_VIEW_PARTS") {
                return None;
            }
            let (wine, alias, guard) = (crate::util::under_wine(), on("UCL_VIEW_ALIAS"), crate::gpu::recomp::pso::part_guard());
            let other = super::sparse::view_keep_or_poison();
            if !wanted(true, wine, alias, guard, other) {
                crate::xlog_warn!("view parts: UCL_VIEW_PARTS is left out (Wine={wine}, UCL_VIEW_ALIAS={alias}, UCL_PART_GUARD={guard}, UCL_VIEW_KEEP or UCL_VIEW_POISON={other})");
                return None;
            }
            started(Box::new(super::page_view::WinePartMaker::new()))
        })
        .as_ref()
}

/// Whether all of `[a, a + n)`, which starts in a window, lies in buffers that are there:
/// `windows` gives the `(base, bytes, the buffer's bytes)` of each window, 0 of one without.
pub(super) fn covered(a: usize, n: usize, windows: impl Fn(usize) -> Option<(usize, usize, usize)>) -> bool {
    let Some(end) = a.checked_add(n) else { return false };
    let mut at = a;
    while at < end {
        let Some((base, bytes, buffer)) = windows(at) else { return false };
        if end.min(base + bytes) > base + buffer {
            return false;
        }
        at = base + bytes;
    }
    true
}

/// Whether all of `[a, a + n)` lies in the one buffer at `a`: `window` gives the `(base, the
/// buffer's bytes)` of the window there.
pub(super) fn in_one_buffer(a: usize, n: usize, window: impl Fn(usize) -> Option<(usize, usize)>) -> bool {
    window(a).is_some_and(|(base, buffer)| (a - base).checked_add(n).is_some_and(|end| end <= buffer))
}

/// Whether the GPU may read on from `a` without a known end (`ViewParts::in_parts`).
#[inline]
pub(super) fn open_ended(a: usize) -> bool {
    global().is_none_or(|p| !p.in_parts(a))
}

/// `ViewParts::ensure` of the process's windows.
#[inline]
pub(super) fn ensure(a: usize, len: usize) -> bool {
    global().is_none_or(|p| p.ensure(a, len))
}

#[cfg(test)]
pub(super) mod tests;
#[cfg(test)]
mod workload;

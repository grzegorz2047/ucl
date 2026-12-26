//! `UCL_IDLE_PIECES=textures|all` (default off; Wine on the PS5 with idle pieces only): whole
//! pieces of 2 MiB of the coherent windows that hold zeros and that nothing is known to use give
//! their direct memory back. Wine shows one shared block of zeros there instead.
//!
//! A store of the CPU gives a piece memory of its own again without UCL (Wine sees the fault). A
//! store of the GPU cannot be repaired: the shared zeros are read-only for it too, so one that UCL
//! did not know of is a GPU fault and never damages other memory. So a piece goes only while it
//! has no mark (`super::mark`: placed buffers, writes recorded, writing views by address) and no
//! writing root view begins in the `REACH` before it, and it is woken by the first mark, which is
//! set as the title records or creates something, before the GPU can get it. Marks stay for good,
//! so a list recorded long ago still counts.
//!
//! `textures`: only under placed textures, whose pixels are elsewhere. `all`: any memory of the
//! title's in the windows; more of it is needed again later. `trial`: the pieces of `all`, but they
//! keep their memory and only the CPU is kept from storing there, so what is not zero any more in
//! one that no store of the CPU was seen in was written by the GPU without UCL knowing: said with
//! its address, where `all` ends the process without a word.

use super::pieces::{covers, REACH};
use super::{Marks, PIECE, ROOT};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// looks in a row a piece must be free for before it goes
const LOOKS: u8 = 3;
/// looks a piece that was not zero is left alone for
const REST: u8 = 15;
/// pieces taken in one look, so that nobody waits long for Wine's lock
const AT_ONCE: usize = 48;

/// What Wine is asked for.
pub(super) trait Memory: Sync {
    /// 0: idle now, 1: not zero, below 0: refused
    fn idle(&self, piece: usize) -> i32;
    /// how many pieces of the range got memory again, or below 0: there was none for one
    fn wake(&self, at: usize, len: usize) -> i32;
}

/// `ps5_idle_info`
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Info {
    version: u64,
    bytes: u64,
    peak_bytes: u64,
    idled: u64,
    woken: u64,
    not_zero: u64,
    wake_failures: u64,
    by_store: u64,
}
const _: () = assert!(std::mem::size_of::<Info>() == 64);

#[link(name = "ntdll", kind = "raw-dylib")]
extern "system" {
    fn NtSetInformationVirtualMemory(process: isize, class: u32, count: usize, ranges: *const [usize; 2], info: *mut c_void, bytes: u32) -> i32;
}

struct Wine;

impl Wine {
    fn info() -> Option<Info> {
        let mut i = Info::default();
        let rc = unsafe { NtSetInformationVirtualMemory(-1, 0x5057_0010, 0, std::ptr::null(), (&raw mut i).cast(), 64) };
        (rc == 0 && i.version == 1).then_some(i)
    }

    fn ask(class: u32, at: usize, len: usize) -> i32 {
        let mut out = -1i32;
        let rc = unsafe { NtSetInformationVirtualMemory(-1, class, 1, &[at, len], (&raw mut out).cast(), 4) };
        if rc == 0 { out } else { -1 }
    }
}

/// Wine's answer to a request about one range; below 0: refused, or it does not know the request.
pub(super) fn ask_wine(class: u32, at: usize, len: usize) -> i32 {
    Wine::ask(class, at, len)
}

impl Memory for Wine {
    fn idle(&self, piece: usize) -> i32 {
        Self::ask(0x5057_0011, piece, PIECE)
    }

    fn wake(&self, at: usize, len: usize) -> i32 {
        Self::ask(0x5057_0012, at, len)
    }
}

/// `trial`: the piece went through Wine once (its zeros are its own again, and Wine keeps the GPU's
/// rights there), and the CPU may only read it.
struct Trial;

fn cpu_may_store(piece: usize, may: bool) -> bool {
    use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_READONLY, PAGE_READWRITE};
    let mut old = 0;
    unsafe { VirtualProtect(piece as *const c_void, PIECE, if may { PAGE_READWRITE } else { PAGE_READONLY }, &mut old) != 0 }
}

/// The first and the last word of `[at, at + len)` that is not zero.
unsafe fn content(at: usize, len: usize) -> Option<(usize, usize)> {
    let words = std::slice::from_raw_parts(at as *const u64, len / 8);
    let first = words.iter().position(|&w| w != 0)?;
    let last = words.iter().rposition(|&w| w != 0)?;
    Some((at + first * 8, at + last * 8))
}

/// The parts of `[at, at + len)` that the CPU still may only read. The title opens others without a
/// fault: a commit or a protect of its own.
fn closed_parts(at: usize, len: usize) -> Vec<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_READONLY};
    let (mut out, mut a) = (Vec::new(), at);
    while a < at + len {
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(a as *const c_void, &mut m, std::mem::size_of_val(&m)) } == 0 {
            break;
        }
        let end = (m.BaseAddress as usize + m.RegionSize).min(at + len);
        if m.State == MEM_COMMIT && m.Protect == PAGE_READONLY {
            out.push((a, end - a));
        }
        a = end;
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Found {
    Zero,
    /// not zero where the CPU could not store: the first and the last word
    Closed(usize, usize),
    /// some of it can be written again and no fault said so: whose content it has is not known
    Opened,
}

/// `parts`: `closed_parts`, asked before and after the look.
fn find(piece: usize, parts: &dyn Fn() -> Vec<(usize, usize)>) -> Found {
    let before = parts();
    let spans: Vec<_> = before.iter().filter_map(|&(a, n)| unsafe { content(a, n) }).collect();
    let after = parts();
    if let (Some(first), Some(last)) = (spans.first(), spans.last()) {
        if before == after {
            return Found::Closed(first.0, last.1);
        }
    }
    if after == [(piece, PIECE)] { Found::Zero } else { Found::Opened }
}

impl Memory for Trial {
    fn idle(&self, piece: usize) -> i32 {
        let rc = Wine.idle(piece);
        if rc != 0 {
            return rc;
        }
        if Wine.wake(piece, PIECE) < 0 || !cpu_may_store(piece, false) {
            return -1;
        }
        // (a store before the protection was not seen)
        if unsafe { content(piece, PIECE) }.is_some() {
            cpu_may_store(piece, true);
            return 1;
        }
        0
    }

    fn wake(&self, at: usize, _: usize) -> i32 {
        if cpu_may_store(at, true) { 1 } else { -1 }
    }
}

fn memory() -> &'static dyn Memory {
    if live() == Some(Mode::Trial) { &Trial } else { &Wine }
}

/// The CPU faulted storing at `at` (`lazy`'s handler): true if it was a piece on trial, which may
/// be written now. Takes no lock: the thread may hold any.
pub(crate) fn stored(at: usize) -> bool {
    if live() != Some(Mode::Trial) || !stored_in(super::marks(), at, &|p| cpu_may_store(p, true)) {
        return false;
    }
    note_store(at);
    true
}

/// Stores of the CPU that faulted, and the address `store_faults` tries.
static STORES: AtomicUsize = AtomicUsize::new(0);
static TRIED: AtomicUsize = AtomicUsize::new(0);

fn note_store(at: usize) {
    STORES.fetch_add(1, Ordering::Relaxed);
    let _ = TRIED.compare_exchange(at, 0, Ordering::SeqCst, Ordering::SeqCst);
}

/// Does a store of the CPU to this word fault? It changes nothing there. If it does, the handler
/// opens the piece. One thread asks at a time.
unsafe fn store_faults(at: usize) -> bool {
    TRIED.store(at, Ordering::SeqCst);
    // not `fetch_or(0)`: the compiler makes that a load. This one needs the right to write even
    // where the value has changed meanwhile.
    let word = &*(at as *const std::sync::atomic::AtomicU64);
    let now = word.load(Ordering::SeqCst);
    let _ = word.compare_exchange(now, now, Ordering::SeqCst, Ordering::SeqCst);
    TRIED.swap(0, Ordering::SeqCst) != at
}

fn stored_in(marks: &[Marks], at: usize, open: &dyn Fn(usize) -> bool) -> bool {
    for m in marks {
        let k = at.wrapping_sub(m.base) / PIECE;
        if at < m.base || k >= m.idle.held.len() || m.idle.tried[k].load(Ordering::SeqCst) == 0 {
            continue;
        }
        // not held before it can be written: what `written_unknown` finds in a held piece is the GPU's
        m.idle.held[k].store(0, Ordering::SeqCst);
        m.idle.looks[k].store(LOOKS + REST, Ordering::Relaxed);
        return open(m.base + k * PIECE);
    }
    false
}

/// A piece on trial that the GPU wrote though nothing said so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Unknown {
    first: usize,
    last: usize,
    /// the nearest root view that writes, below it: how far
    root: Option<usize>,
    /// a store of the CPU there still faults, so it was not the CPU's by this address
    faults: bool,
}

/// Look into the pieces on trial; those found are on trial no more.
fn written_unknown(mem: &dyn Memory, marks: &[Marks], find: &dyn Fn(usize) -> Found, store: &dyn Fn(usize) -> bool) -> (Vec<Unknown>, u32) {
    let (mut out, mut opened) = (Vec::new(), 0);
    for m in marks {
        for k in 0..m.idle.held.len() {
            if m.idle.held[k].load(Ordering::SeqCst) == 0 {
                continue;
            }
            let at = m.base + k * PIECE;
            let found = find(at);
            if found == Found::Zero {
                continue;
            }
            let _taking = TAKING.lock().unwrap_or_else(|e| e.into_inner());
            if m.idle.held[k].swap(0, Ordering::SeqCst) == 0 {
                continue; // a mark or a store of the CPU, meanwhile
            }
            m.idle.looks[k].store(LOOKS + REST, Ordering::Relaxed);
            let Found::Closed(first, last) = found else {
                // (left as the title made it: it may have decommitted some)
                opened += 1;
                continue;
            };
            let faults = store(first);
            mem.wake(at, PIECE);
            let root = m.of(m.base, at - m.base).iter().rposition(|p| p.load(Ordering::Relaxed) & ROOT != 0);
            out.push(Unknown { first, last, faults, root: root.map(|page| first - (m.base + page * super::PAGE)) });
        }
    }
    (out, opened)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Textures,
    All,
    Trial,
}

fn parse(v: Option<&str>) -> Option<Mode> {
    match v.map(str::trim) {
        Some("textures") => Some(Mode::Textures),
        Some("all") => Some(Mode::All),
        Some("trial") => Some(Mode::Trial),
        _ => None,
    }
}

/// The mode asked for, where Wine can do it.
pub(super) fn live() -> Option<Mode> {
    static MODE: OnceLock<Option<Mode>> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("UCL_IDLE_PIECES").ok().as_deref())?;
        let able = crate::util::under_wine() && Wine::info().is_some();
        if !able {
            crate::xlog_warn!("idle pieces: asked for, but not something this system can do");
        }
        able.then_some(mode)
    })
}

/// What became of a store to a piece that was idle, as the write watch saw it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Watch {
    Kept,
    /// Wine gave the piece its memory again, but the store at this page (4 KiB) was not noted
    Lost(usize),
    /// the memory for the check was refused
    Unknown,
}

/// All pages stored to since the last reset must be among those `seen`.
fn watched(seen: &[usize], stored: &[usize]) -> Watch {
    stored.iter().find(|page| !seen.contains(page)).map_or(Watch::Kept, |page| Watch::Lost(*page))
}

/// Whether Wine still notes stores to a piece it woke: UCL sends to the GPU only what the write
/// watch names, so a store that is not noted leaves old bytes there. The first store wakes the
/// piece, the others are to other pages of it. One look at the end: a look with a reset between them
/// protects the piece again and would hide that the wake did not. Then several threads store at
/// once, `ROUNDS` times: one of them wakes the piece while the others are on their way.
fn check_watch(mem: &dyn Memory) -> Watch {
    use windows_sys::Win32::System::Memory::{GetWriteWatch, VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    const RESET: u32 = 1;
    let base = unsafe { VirtualAlloc(std::ptr::null(), 2 * PIECE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
    if base == 0 {
        return Watch::Unknown;
    }
    let piece = base.next_multiple_of(PIECE);
    let look = || {
        let mut pages = vec![std::ptr::null_mut::<c_void>(); PIECE / 4096];
        let (mut n, mut grain) = (pages.len(), 0u32);
        let rc = unsafe { GetWriteWatch(RESET, piece as *const c_void, PIECE, pages.as_mut_ptr(), &mut n, &mut grain) };
        (rc == 0).then(|| pages[..n].iter().map(|&p| (p as usize - piece) / 4096).collect::<Vec<_>>())
    };
    let out = (|| {
        look()?;
        if mem.idle(piece) != 0 {
            return None;
        }
        let stored = [0x40, 0x150, 0x1f0];
        for page in stored {
            unsafe { ((piece + page * 4096) as *mut u64).write_volatile(1) };
        }
        let one = watched(&look()?, &stored);
        if one != Watch::Kept {
            return Some(one);
        }
        const THREADS: usize = 4;
        const ROUNDS: usize = 32;
        for _ in 0..ROUNDS {
            // zeros again, or it would not go
            unsafe { std::ptr::write_bytes(piece as *mut u8, 0, PIECE) };
            look()?;
            if mem.idle(piece) != 0 {
                return None;
            }
            let start = std::sync::Barrier::new(THREADS);
            std::thread::scope(|s| {
                for t in 0..THREADS {
                    let start = &start;
                    s.spawn(move || {
                        start.wait();
                        for page in (t..PIECE / 4096).step_by(THREADS) {
                            unsafe { ((piece + page * 4096) as *mut u64).write_volatile(1) };
                        }
                    });
                }
            });
            let all: Vec<usize> = (0..PIECE / 4096).collect();
            let many = watched(&look()?, &all);
            if many != Watch::Kept {
                return Some(many);
            }
        }
        Some(Watch::Kept)
    })();
    unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
    out.unwrap_or(Watch::Unknown)
}

/// The pieces of one window.
pub(super) struct State {
    /// 1: idle, or about to be
    held: Box<[AtomicU8]>,
    /// 1: was ever held
    tried: Box<[AtomicU8]>,
    /// below `LOOKS`: looks in a row it was free for; above: looks it is still left alone for
    looks: Box<[AtomicU8]>,
}

impl State {
    pub(super) fn new(size: usize) -> State {
        let zeros = || (0..size / PIECE).map(|_| AtomicU8::new(0)).collect();
        State { held: zeros(), tried: zeros(), looks: zeros() }
    }
}

/// Held while a piece goes idle or is woken: whoever finds a piece held waits for the look that
/// takes it. Nothing else is locked under it but the list of the title's blocks.
static TAKING: Mutex<()> = Mutex::new(());
static LATE_FAILURES: AtomicU64 = AtomicU64::new(0);

/// `[va, va + len)` was marked with `bits`: what is idle there gets its memory again.
pub(super) fn marked(m: &Marks, va: usize, len: usize, bits: u8) {
    if live().is_some() {
        let woken = needed(memory(), m, va, if bits & ROOT != 0 { len.saturating_add(REACH) } else { len });
        if woken != 0 {
            // (written out at once: a GPU fault ends the process with no word)
            crate::xlog_info!("idle pieces: {woken} given memory again for {va:#x} +{len:#x}, marks {bits:#x}");
            crate::log::flush();
        }
    }
}

/// The block `[va, va + len)` of the title's went: it may be UCL's own next.
pub(super) fn gone(m: &Marks, va: usize, len: usize) {
    if live().is_some() {
        needed(memory(), m, va, len);
    }
}

/// How many pieces got memory again.
pub(super) fn needed(mem: &dyn Memory, m: &Marks, va: usize, len: usize) -> usize {
    let end = va.saturating_add(len);
    let mut woken = 0;
    if len == 0 || end <= m.base {
        return woken;
    }
    let first = (va.max(m.base) - m.base) / PIECE;
    for k in first..(end - m.base).div_ceil(PIECE).min(m.idle.held.len()) {
        if m.idle.held[k].load(Ordering::SeqCst) == 0 {
            continue;
        }
        let _taking = TAKING.lock().unwrap_or_else(|e| e.into_inner());
        if m.idle.held[k].load(Ordering::SeqCst) == 0 {
            continue;
        }
        if mem.wake(m.base + k * PIECE, PIECE) < 0 {
            // (as a page of `lazy` that cannot be committed: the title was promised this memory)
            if LATE_FAILURES.fetch_add(1, Ordering::Relaxed).is_power_of_two() || LATE_FAILURES.load(Ordering::Relaxed) == 1 {
                crate::xlog_error!("idle pieces: no memory for the piece at {:#x}, which the GPU is to write", m.base + k * PIECE);
            }
            continue;
        }
        m.idle.held[k].store(0, Ordering::SeqCst);
        m.idle.looks[k].store(LOOKS + REST, Ordering::Relaxed);
        woken += 1;
    }
    woken
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Look {
    pub(super) taken: usize,
    pub(super) not_zero: usize,
    pub(super) refused: usize,
    /// free, but left for the next look
    pub(super) left: usize,
    /// the first and the last piece taken
    pub(super) span: Option<(usize, usize)>,
}

/// One look at all pieces: those free for `LOOKS` looks go idle. `title`: the title's blocks,
/// `textures`: where its textures are (None: anywhere will do), both sorted, merged and apart;
/// `still`: whether a piece is in a block of the title's now.
pub(super) fn look(mem: &dyn Memory, marks: &[Marks], title: &[(usize, usize)], textures: Option<&[(usize, usize)]>, still: &dyn Fn(usize) -> bool) -> Look {
    let mut out = Look::default();
    for m in marks {
        for k in 0..m.idle.held.len() {
            if m.idle.held[k].load(Ordering::SeqCst) != 0 {
                continue;
            }
            let at = m.base + k * PIECE;
            let from = at.saturating_sub(REACH).max(m.base);
            let unused = || {
                m.of(at, PIECE).iter().all(|p| p.load(Ordering::SeqCst) == 0)
                    && m.of(from, at - from).iter().all(|p| p.load(Ordering::SeqCst) & ROOT == 0)
            };
            let looks = m.idle.looks[k].load(Ordering::Relaxed);
            if looks > LOOKS {
                m.idle.looks[k].store(if looks == LOOKS + 1 { 0 } else { looks - 1 }, Ordering::Relaxed);
                continue;
            }
            if !covers(title, at, PIECE) || textures.is_some_and(|t| !covers(t, at, PIECE)) || !unused() {
                m.idle.looks[k].store(0, Ordering::Relaxed);
                continue;
            }
            if looks < LOOKS {
                m.idle.looks[k].store(looks + 1, Ordering::Relaxed);
                continue;
            }
            if out.taken >= AT_ONCE {
                out.left += 1;
                continue;
            }
            let _taking = TAKING.lock().unwrap_or_else(|e| e.into_inner());
            m.idle.tried[k].store(1, Ordering::SeqCst);
            m.idle.held[k].store(1, Ordering::SeqCst);
            // (a mark set, or a block freed, before this did not see it held; one after waits)
            let rc = if unused() && still(at) { mem.idle(at) } else { 1 };
            match rc {
                0 => {
                    out.taken += 1;
                    out.span = Some((out.span.map_or(at, |s| s.0), at));
                    continue;
                }
                1 => out.not_zero += 1,
                _ => out.refused += 1,
            }
            m.idle.held[k].store(0, Ordering::SeqCst);
            m.idle.looks[k].store(LOOKS + REST, Ordering::Relaxed);
        }
    }
    out
}

/// Look every second from now on, if asked for.
pub(crate) fn start() {
    let Some(mode) = live() else { return };
    match check_watch(&Wine) {
        Watch::Kept => crate::xlog_info!("idle pieces: stores to a woken piece are noted"),
        Watch::Unknown => crate::xlog_warn!("idle pieces: could not check that stores to a woken piece are noted"),
        Watch::Lost(page) => {
            crate::xlog_error!("idle pieces: off, this Wine does not note a store to a woken piece (page {page:#x})");
            return;
        }
    }
    let run = move || {
        let (mut said, mut total, mut ticks, mut found) = (Info::default(), Look::default(), 0u32, 0u32);
        let (mut reopened, mut tests) = (0u32, 0u32);
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let title = super::super::title_coherent_ranges();
            let textures = (mode == Mode::Textures).then(|| {
                let (mut all, sampled) = crate::hle::d3d12x::title_textures::placed_texture_ranges_snapshot();
                all.extend(sampled);
                super::super::merge_ranges(&all)
            });
            let l = look(memory(), super::marks(), &title, textures.as_deref(), &|p| covers(&super::super::title_coherent_ranges(), p, PIECE));
            if mode == Mode::Trial {
                let (unknown, opened) = written_unknown(memory(), super::marks(), &|p| find(p, &|| closed_parts(p, PIECE)), &|at| unsafe { store_faults(at) });
                if opened != 0 {
                    reopened += opened;
                    crate::xlog_info!("idle pieces: {opened} on trial can be written again without a fault, a commit or protect of the title's ({reopened} so far)");
                }
                for u in unknown {
                    found += 1;
                    if found <= 200 {
                        let block = title.iter().find(|b| u.first >= b.0 && u.first < b.0 + b.1);
                        let words: Vec<String> = (0..4).map(|i| format!("{:08x}", unsafe { ((u.first & !7) as *const u32).add(i).read_volatile() })).collect();
                        crate::xlog_info!(
                            "idle pieces: {:#x}..{:#x} was written and nothing said so (#{found}); a store of the CPU there {}; block {:x?}, nearest writing root view {:x?} below, starts {}",
                            u.first, u.last + 8, if u.faults { "faults" } else { "DOES NOT FAULT" }, block, u.root, words.join(" ")
                        );
                    }
                }
            }
            if let Some((first, _)) = l.span.filter(|_| mode == Mode::Trial && tests < 12) {
                // (right after it was closed; the piece leaves the trial by this)
                tests += 1;
                let faults = unsafe { store_faults(first + 0x8_0000) };
                crate::xlog_info!("idle pieces: a store of the CPU to {:#x}, closed just now, {}; {} stores faulted so far", first + 0x8_0000, if faults { "faults" } else { "DOES NOT FAULT" }, STORES.load(Ordering::Relaxed));
            }
            total.taken += l.taken;
            total.refused += l.refused;
            if let Some((first, last)) = l.span {
                crate::xlog_info!("idle pieces: {} taken, {first:#x}..{:#x}", l.taken, last + PIECE);
            }
            ticks += 1;
            let Some(i) = Wine::info().filter(|i| ticks % 10 == 0 && (i.idled, i.woken, i.wake_failures) != (said.idled, said.woken, said.wake_failures)) else { continue };
            said = i;
            crate::xlog_info!(
                "idle pieces ({mode:?}): {} MB idle, at most {}; given back {} MB, woken {} MB ({} by a store of the CPU), {} looked at that were not zero, {} refused, {} wakes without memory, {} left for the next look",
                i.bytes >> 20, i.peak_bytes >> 20, i.idled * 2, i.woken * 2, i.by_store * 2, i.not_zero, total.refused, i.wake_failures, l.left
            );
        }
    };
    match std::thread::Builder::new().name("ucl-idle-pieces".into()).spawn(run) {
        Ok(_) => crate::xlog_info!("idle pieces: on ({mode:?})"),
        Err(e) => crate::xlog_warn!("idle pieces: no thread: {e}"),
    }
}

#[cfg(test)]
mod tests;

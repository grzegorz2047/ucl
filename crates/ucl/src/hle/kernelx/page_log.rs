//! Diagnostic: the last events on the title's 64 KiB pages, for the report of an unhandled
//! exception (`describe`): what happened lately at the pages the registers point into.

use std::collections::VecDeque;
use std::sync::Mutex;

const KEEP: usize = 400_000;
const PAGE: usize = 0x1_0000;

#[derive(Clone, Copy)]
struct Event {
    at_ms: u64,
    what: &'static str,
    /// the address the event is at, a second address (a move's source) and a number (page / bytes)
    a: usize,
    b: usize,
    n: usize,
}

static LOG: Mutex<VecDeque<Event>> = Mutex::new(VecDeque::new());
static COUNTS: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

pub(crate) fn now_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// Kinds of events `COUNTS` has room for without growing.
const KINDS: usize = 64;

/// Room for the whole log and its counts, taken before the lazy pages' fault handler is
/// installed: it notes too (`note_from_handler`), and must not allocate on a thread that may
/// hold the heap's lock.
pub fn reserve() {
    let _ = now_ms();
    let mut g = LOG.lock().unwrap_or_else(|e| e.into_inner());
    let len = g.len();
    if g.capacity() < KEEP {
        g.reserve_exact(KEEP - len);
    }
    drop(g);
    let mut c = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let kinds = c.len();
    if c.capacity() < KINDS {
        c.reserve_exact(KINDS - kinds);
    }
}

/// `note` from an exception handler: never waits for a lock and never allocates (the event
/// is dropped instead: false).
pub fn note_from_handler(what: &'static str, a: usize, b: usize, n: usize) -> bool {
    let Ok(mut g) = LOG.try_lock() else { return false };
    if g.len() >= KEEP {
        g.pop_front();
    } else if g.len() == g.capacity() {
        return false;
    }
    g.push_back(Event { at_ms: now_ms(), what, a, b, n });
    drop(g);
    let Ok(mut c) = COUNTS.try_lock() else { return true };
    let room = c.len() < c.capacity();
    match c.iter().position(|e| e.0 == what) {
        Some(i) => c[i].1 += 1,
        None if room => c.push((what, 1)),
        None => {}
    }
    true
}

/// `what` happened at address `a` (`b`: another address it involves, `n`: a page number or bytes).
pub fn note(what: &'static str, a: usize, b: usize, n: usize) {
    let mut g = LOG.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() >= KEEP {
        g.pop_front();
    }
    g.push_back(Event { at_ms: now_ms(), what, a, b, n });
    drop(g);
    let mut c = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    match c.iter_mut().find(|e| e.0 == what) {
        Some(e) => e.1 += 1,
        None => c.push((what, 1)),
    }
}

/// The events so far by kind.
pub fn counts() -> String {
    // (called from the exception filter, perhaps with the lock held by the thread that faulted)
    let Ok(c) = COUNTS.try_lock() else { return "(busy)".into() };
    c.iter().map(|(w, n)| format!("{n} {w}")).collect::<Vec<_>>().join(", ")
}

/// The last events (up to 6) at the 64 KiB page of `addr`, newest first; empty: none kept.
pub fn describe(addr: usize) -> String {
    let page = addr & !(PAGE - 1);
    let Ok(g) = LOG.try_lock() else { return String::new() };
    let now = now_ms();
    let hit = |e: &&Event| (e.a..e.a + if e.what.starts_with("DirectStorage") { e.n.max(1) } else { PAGE }).contains(&addr) || e.a & !(PAGE - 1) == page || (e.b != 0 && e.b & !(PAGE - 1) == page);
    g.iter().rev().filter(hit).take(6).map(|e| show(e, now)).collect::<Vec<_>>().join("; ")
}

fn show(e: &Event, now: u64) -> String {
    format!("{} ms ago: {} at {:#x}{}{}", now.saturating_sub(e.at_ms), e.what, e.a, if e.b != 0 { format!(" (other address {:#x})", e.b) } else { String::new() }, if e.n != 0 { format!(" [{:#x}]", e.n) } else { String::new() })
}

/// The last events (up to 12, newest first) of the physical page last mapped at the 64 KiB
/// page of `addr`, at whatever address they happened: where the page was before, whether its
/// bytes went home, and what DirectStorage wrote or a first touch found at those addresses.
/// Then what its home holds now. Empty: no mapping there is kept.
pub fn page_history(addr: usize) -> String {
    let page = addr & !(PAGE - 1);
    let Ok(g) = LOG.try_lock() else { return String::new() };
    // (where an event put its page: "mapped elsewhere" names the old address first)
    let placed_at = |e: &Event| match e.what {
        w if w.starts_with("page mapped elsewhere") => Some(e.b),
        w if w.starts_with("page mapped") || w.starts_with("page moved here") || w.starts_with("page aliased") => Some(e.a),
        _ => None,
    };
    let Some(p) = g.iter().rev().find(|e| placed_at(e).is_some_and(|a| a & !(PAGE - 1) == page)).map(|e| e.n).filter(|&p| p != 0) else { return String::new() };
    let now = now_ms();
    // (a DirectStorage event's number is bytes, not a page)
    let of_p = |e: &Event| e.n == p && !e.what.starts_with("DirectStorage");
    // the 64 KiB pages it was at: what was written there by DirectStorage, or first touched
    let mut places: Vec<usize> = g.iter().filter(|e| of_p(e)).flat_map(|e| [e.a, e.b]).filter(|&a| a != 0).map(|a| a & !(PAGE - 1)).collect();
    places.sort_unstable();
    places.dedup();
    let at_a_place = |e: &Event| {
        let len = if e.what.starts_with("DirectStorage") { e.n.max(1) } else { 1 };
        (e.what.starts_with("DirectStorage") || e.what.starts_with("first touch")) && places.iter().any(|&pl| e.a < pl + PAGE && e.a + len > pl)
    };
    let events = g.iter().rev().filter(|e| of_p(e) || at_a_place(e)).take(12).map(|e| show(e, now)).collect::<Vec<_>>();
    drop(g);
    // (its home now: the bytes may be there; a busy lock is not waited for in a crash report)
    let home = super::PHYS_BLOCKS.try_lock().ok().and_then(|b| super::page_home_in(&b, p));
    let home = home.map_or(String::new(), |h| format!(" (home {h:#x}: {})", page_bytes(h)));
    format!("page {p:#x}{home}: {}", events.join("; "))
}

/// Per 64 KiB page the GPU's results were copied back into: when last (ms) and how often. Not
/// events of `LOG`: a frame has thousands, which would push the older ones out.
/// One small number UCL stored for the title after the call that asked for it (`small_write`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmallWrite {
    pub asked: usize,
    pub value: u64,
    pub bytes: u8,
    pub count: u32,
    pub ms: u64,
    pub who: &'static str,
}

/// The last such store at each address, and how many found no room here.
#[derive(Default)]
pub struct SmallWrites {
    last: std::collections::HashMap<usize, SmallWrite>,
    left_out: u64,
}

impl SmallWrites {
    /// More addresses than a title has cells for its GPU's progress.
    const MOST: usize = 200_000;

    pub fn note(&mut self, at: usize, w: SmallWrite) {
        if self.last.len() >= Self::MOST && !self.last.contains_key(&at) {
            self.left_out += 1;
            return;
        }
        let count = self.last.get(&at).map_or(0, |l| l.count);
        self.last.insert(at, SmallWrite { count: count.saturating_add(1), ..w });
    }

    /// A line for each address, in order, and a first one that says how much is missing.
    pub fn text(&self, now: u64) -> String {
        use std::fmt::Write;
        let mut all: Vec<_> = self.last.iter().collect();
        all.sort_unstable_by_key(|e| *e.0);
        let mut out = format!("{} addresses, {} stores left out\n", all.len(), self.left_out);
        for (at, w) in all {
            let _ = writeln!(out, "{at:#x} asked {:#x} value {:#x} bytes {} count {} {} ms ago {}", w.asked, w.value, w.bytes, w.count, now.saturating_sub(w.ms), w.who);
        }
        out
    }
}

static SMALL_WRITES: Mutex<Option<SmallWrites>> = Mutex::new(None);

/// UCL stores `value` (`bytes` of it) at `at` for the title, which asked for it at `asked`, later
/// than that call: by then the title may use the memory for something else. Kept for a crash
/// report, with `UCL_CRASH_HEAPS=1` only.
pub fn small_write(who: &'static str, asked: usize, at: usize, value: u64, bytes: u8) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("UCL_CRASH_HEAPS").is_ok_and(|v| v.trim() == "1")) {
        return;
    }
    let ms = now_ms();
    SMALL_WRITES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).note(at, SmallWrite { asked, value, bytes, count: 0, ms, who });
}

/// For a crash report: `SmallWrites::text` into `file` and how many addresses it has (0 and no
/// file: no such store was ever made). None: busy.
pub fn small_writes_to(file: &std::path::Path) -> Option<Result<usize, std::io::ErrorKind>> {
    let g = SMALL_WRITES.try_lock().ok()?;
    let Some(all) = g.as_ref() else { return Some(Ok(0)) };
    let text = all.text(now_ms());
    Some(std::fs::write(file, &text).map(|_| text.lines().count() - 1).map_err(|e| e.kind()))
}

static GPU_LANDED: Mutex<Option<std::collections::HashMap<usize, (u64, u32)>>> = Mutex::new(None);

/// The GPU's results were stored into the title's page at `at`, through the mapping at `here`.
pub fn gpu_landed(at: usize, here: usize) {
    let now = now_ms();
    let mut g = GPU_LANDED.lock().unwrap_or_else(|e| e.into_inner());
    let pages = g.get_or_insert_with(Default::default);
    let (at, here) = (at & !(PAGE - 1), here & !(PAGE - 1));
    for page in [Some(at), (here != at).then_some(here)].into_iter().flatten() {
        let e = pages.entry(page).or_insert((0, 0));
        *e = (now, e.1.saturating_add(1));
    }
}

/// What happens to a view through which the GPU sees a page of the title's memory itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewStep {
    Made,
    /// Not wanted any more; the GPU may still have it.
    Leaving,
    Dropped,
}

/// page → how many views of it were made, and when and at which GPU address the last of each
/// step was
static PAGE_VIEWS: Mutex<Option<std::collections::HashMap<usize, (u32, [Option<(u64, usize)>; 3])>>> = Mutex::new(None);

/// The view of the page at `c` that the title's GPU address `w` shows came to `step`.
pub fn page_view(c: usize, w: usize, step: ViewStep) {
    let now = now_ms();
    let mut g = PAGE_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let e = g.get_or_insert_with(Default::default).entry(c & !(PAGE - 1)).or_default();
    e.0 += (step == ViewStep::Made) as u32;
    e.1[step as usize] = Some((now, w));
}

/// The GPU address that showed the page of `addr` last, when it is another than the page's own.
pub fn seen_at(addr: usize) -> Option<usize> {
    let g = PAGE_VIEWS.try_lock().ok()?;
    let (_, w) = g.as_ref()?.get(&(addr & !(PAGE - 1)))?.1[ViewStep::Made as usize]?;
    let w = w + (addr & (PAGE - 1));
    (w != addr).then_some(w)
}

/// For a crash report: what `page_view` was told of the page of `addr`.
pub fn page_views_at(addr: usize) -> String {
    let Ok(g) = PAGE_VIEWS.try_lock() else { return "GPU views: busy".into() };
    let Some((n, at)) = g.as_ref().and_then(|p| p.get(&(addr & !(PAGE - 1)))) else { return "the GPU never saw its page itself".into() };
    let now = now_ms();
    let ago = |s: ViewStep| at[s as usize].map_or("never".into(), |(ms, w)| format!("{} ms ago at {w:#x}", now.saturating_sub(ms)));
    format!("the GPU saw its page itself: {n} views, last made {}, last leaving {}, last dropped {}", ago(ViewStep::Made), ago(ViewStep::Leaving), ago(ViewStep::Dropped))
}

/// For a crash report: what `gpu_landed` was told of the page of `addr`.
pub fn gpu_landed_at(addr: usize) -> String {
    let Ok(g) = GPU_LANDED.try_lock() else { return "GPU results: busy".into() };
    match g.as_ref().and_then(|p| p.get(&(addr & !(PAGE - 1)))) {
        Some((ms, n)) => format!("GPU results copied into its page {n} times, last {} ms ago", now_ms().saturating_sub(*ms)),
        None => "no GPU results ever copied into its page".into(),
    }
}

/// For a crash report: (64 KiB pages, copies, ms since the last) `gpu_landed` was told of in
/// `[start, start + len)`.
pub fn gpu_landed_in(start: usize, len: usize) -> Option<(usize, u64, u64)> {
    let g = GPU_LANDED.try_lock().ok()?;
    let mut sum = (0, 0, 0);
    let pages = g.as_ref().into_iter().flatten().filter(|(at, _)| (start & !(PAGE - 1)..start + len).contains(at));
    for (_, &(ms, n)) in pages {
        sum = (sum.0 + 1, sum.1 + n as u64, ms.max(sum.2));
    }
    Some((sum.0, sum.1, if sum.0 == 0 { 0 } else { now_ms().saturating_sub(sum.2) }))
}

/// `UCL_CRASH_PEEK=0x1234000:3,...`: words of the title's image a crash report shows, by their
/// offset in it and how many (at most 64 each).
pub fn parse_peek(v: &str) -> Vec<(usize, usize)> {
    v.split(',').filter_map(|p| {
        let (at, n) = p.trim().split_once(':').unwrap_or((p.trim(), "1"));
        let at = usize::from_str_radix(at.trim().trim_start_matches("0x"), 16).ok()?;
        Some((at, n.trim().parse::<usize>().ok()?.clamp(1, 64)))
    }).collect()
}

/// The eight-byte words from 64 bytes before `addr` to 192 after it, for a crash report: an
/// object whose fields are not what they should be shows whether they are zeros, another
/// object's data or a torn pointer. `[..]` marks `addr`; empty if they cannot all be read. At
/// the start of memory (a block's first object) they begin there.
pub fn words_around(addr: usize) -> String {
    let words = words_from(addr, (addr & !7).saturating_sub(64));
    if words.is_empty() { words_from(addr, (addr & !7).saturating_sub(64).max(addr & !0xFFF)) } else { words }
}

/// The 64 KiB page of `addr`, 32 words a line, without the lines that are all zeros or cannot
/// be read: a crash report's copy of a block whose content is not what it should be.
pub fn dump_page(addr: usize, mut line: impl FnMut(usize, String)) {
    let page = addr & !(PAGE - 1);
    for at in (page..page + PAGE).step_by(256) {
        let words = words_from(usize::MAX, at);
        if words.split(' ').any(|w| !w.is_empty() && w != "0") {
            line(at, words);
        }
    }
}

/// `value` is not an address, but its low half with the high half of one of `known` is within
/// 512 KiB of that one: the address it would be if its high half were not another value's.
pub fn with_a_known_high_half(value: usize, known: &[usize]) -> Option<usize> {
    known.iter().filter(|&&k| k >> 32 != 0 && k >> 32 != value >> 32 && value >> 32 != 0).find_map(|&k| {
        let at = k & !0xFFFF_FFFF | value & 0xFFFF_FFFF;
        (at.abs_diff(k) < 512 << 10).then_some(at)
    })
}

fn words_from(addr: usize, start: usize) -> String {
    const WORDS: usize = 32;
    let (mut buf, mut got) = ([0u64; WORDS], 0usize);
    let ok = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            start as *const std::ffi::c_void,
            buf.as_mut_ptr().cast(),
            WORDS * 8,
            &mut got,
        )
    };
    if ok == 0 || got != WORDS * 8 {
        return String::new();
    }
    let word = |(i, w): (usize, &u64)| if start + i * 8 == addr & !7 { format!("[{w:x}]") } else { format!("{w:x}") };
    buf.iter().enumerate().map(word).collect::<Vec<_>>().join(" ")
}

/// What the 64 KiB page of `addr` holds now: how many of its bytes that can be read are not
/// zero (and of the 256 around `addr`). Read 4 KiB at a time with ReadProcessMemory into the
/// stack: a page another thread decommits meanwhile is a failed read, not a second fault in
/// the crash report, and a lazy page is not committed by looking at it.
pub fn page_bytes(addr: usize) -> String {
    const PIECE: usize = 0x1000;
    let page = addr & !(PAGE - 1);
    let (mut readable, mut nonzero, mut near) = (0usize, 0usize, 0usize);
    let mut buf = [0u8; PIECE];
    for at in (page..page + PAGE).step_by(PIECE) {
        let mut got = 0usize;
        let ok = unsafe {
            windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                at as *const std::ffi::c_void,
                buf.as_mut_ptr().cast(),
                PIECE,
                &mut got,
            )
        };
        if ok == 0 || got != PIECE {
            continue;
        }
        readable += PIECE;
        for (i, &b) in buf.iter().enumerate() {
            if b != 0 {
                nonzero += 1;
                if (addr.saturating_sub(128)..addr + 128).contains(&(at + i)) {
                    near += 1;
                }
            }
        }
    }
    if readable == 0 {
        return "not committed".into();
    }
    format!("{nonzero} of {readable} readable bytes not zero ({near} of the 256 around the address)")
}

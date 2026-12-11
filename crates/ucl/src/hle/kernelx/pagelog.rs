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

fn now_ms() -> u64 {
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

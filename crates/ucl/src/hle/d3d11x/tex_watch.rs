//! Alias-aware `PAGE_READONLY` + VEH write-tracking for raw guest textures and buffers.
//!
//! Isolated writes incur no cooldown; repeated writes within `HOT_WINDOW_FRAMES` trigger a
//! graduated cooldown. Ranges with up to `MAX_HOT_PARTIAL` cooling or pending-IO pages still
//! watch calm pages and hash the rest. The target of a file read is not watched until the read
//! is done; other system-call writes record their range for `IO_DEADLINE`.
//! Set `UCL_TEX_WATCH=0` to disable.
use crate::hle::kernelx::{era32, process::enter_no_suspend};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, Once, OnceLock};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, STATUS_PENDING};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, ReadProcessMemory, EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{
    VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_READONLY, PAGE_READWRITE,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const PAGE: usize = 4096;
const HOT_WINDOW_FRAMES: u64 = 16;
const HOT_CAP: usize = 4096;
const MAX_HOT_PARTIAL: usize = 4;
const IO_DEADLINE: Duration = Duration::from_secs(2);
const IO_CAP: usize = 256;
const STAMP_SLOTS: usize = 8192;
/// A token with more slots is always checked under the lock.
const MAX_TOKEN_SLOTS: usize = 64;

/// Where the title sees a watched page.
struct Aliases {
    /// Read-only for the watch.
    ours: Vec<usize>,
    /// Read-only because the title made it so.
    titles: Vec<usize>,
}

#[derive(Default)]
struct WatchState {
    /// The page behind each of `Aliases::ours`.
    by_va: HashMap<usize, (usize, usize)>,
    /// The page behind each of `Aliases::titles`.
    by_title_va: HashMap<usize, (usize, usize)>,
    by_bk: HashMap<(usize, usize), Aliases>,
    gen_map: HashMap<(usize, usize), u64>,
    write_hist: HashMap<(usize, usize), (u64, u32)>,
    hot_until: HashMap<(usize, usize), u64>,
    sys_writes: Vec<(usize, usize, Instant)>,
    sys_full_until: Option<Instant>,
    /// Targets of file reads as `(lo, hi, OVERLAPPED)`, with 0 until the call returns.
    reads: Vec<(usize, usize, usize)>,
}

pub(crate) struct WatchToken {
    map_epoch: u64,
    watch_epoch: u64,
    pages: Vec<((usize, usize), u64)>,
    /// The slots of `pages` in `STAMPS`, each with its stamp at a time when all pages were clean.
    /// Empty if there are too many.
    slots: Vec<(u16, AtomicU64)>,
    hot: Vec<(usize, usize, u64)>,
}

impl WatchToken {
    /// False if some pages are only compared by their hash.
    pub(super) fn fully_watched(&self) -> bool {
        self.hot.is_empty()
    }
}

static STATE: Mutex<Option<WatchState>> = Mutex::new(None);
static WATCHED_COUNT: AtomicUsize = AtomicUsize::new(0);
static WATCH_EPOCH: AtomicU64 = AtomicU64::new(1);
static FRAME_TICK: AtomicU64 = AtomicU64::new(0);
static VEH_ONCE: Once = Once::new();
/// Protection changes made here, per 256 KiB of address space.
static PROTECT_COUNT: [AtomicU64; 8192] = [const { AtomicU64::new(0) }; 8192];

/// Lets `is_clean` answer without the lock. A page can leave the watch in two ways, both under
/// `STATE`: alone, which raises the stamp of its slot, or with all others, which raises
/// `WATCH_EPOCH`. The number goes up before the page gets writable again, and x86 shows writes to
/// all cores in order, so whoever sees a new byte also sees the new number. A token takes its
/// stamps under `STATE` while all of its pages are watched. As long as they and `WATCH_EPOCH` are
/// the same, no page has left. Arming raises nothing, as it only takes the right to write away.
static STAMPS: [AtomicU64; STAMP_SLOTS] = [const { AtomicU64::new(0) }; STAMP_SLOTS];

/// By backing and not by address, as a write through any alias counts. If another page of the
/// slot leaves, that only costs a check under the lock.
fn stamp_slot((section, offset): (usize, usize)) -> u16 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let x = (section as u64).wrapping_mul(K) ^ (offset >> 16) as u64;
    (x.wrapping_mul(K) >> 51) as u16 // 13 bits, as `STAMP_SLOTS`
}

/// Call it with `STATE` held, while all `pages` are watched.
fn stamps_of(pages: &[((usize, usize), u64)]) -> Vec<(u16, AtomicU64)> {
    let mut slots: Vec<u16> = pages.iter().map(|&(bk, _)| stamp_slot(bk)).collect();
    slots.sort_unstable();
    slots.dedup();
    if slots.len() > MAX_TOKEN_SLOTS { return Vec::new(); }
    slots.into_iter().map(|s| (s, AtomicU64::new(STAMPS[s as usize].load(Ordering::Relaxed)))).collect()
}

/// True only if no page of the token has left the watch alone. The epochs tell the rest.
fn stamps_same(tok: &WatchToken) -> bool {
    !tok.slots.is_empty()
        && tok.slots.iter().all(|(s, seen)| {
            STAMPS[*s as usize].load(Ordering::Acquire) == seen.load(Ordering::Relaxed)
        })
}

fn protect_slots(va: usize, len: usize) -> impl Iterator<Item = &'static AtomicU64> {
    let lo = va >> 18;
    let hi = va.saturating_add(len).div_ceil(1 << 18).min(lo.saturating_add(8192));
    (lo..hi).map(|i| &PROTECT_COUNT[i % 8192])
}

fn bump_protect(va: usize, len: usize) {
    for c in protect_slots(va, len) {
        c.fetch_add(1, Ordering::Release);
    }
}

/// Changes whenever a page watch alters a protection intersecting `[va, va + len)`.
pub(super) fn protect_count(va: usize, len: usize) -> u64 {
    protect_slots(va, len).fold(0u64, |acc, c| acc.wrapping_add(c.load(Ordering::Acquire)))
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_TEX_WATCH").ok().as_deref() != Some("0"))
}

/// The scheduler must not suspend a thread that holds this lock: exports land under it.
fn with_state<R>(f: impl FnOnce(&mut WatchState) -> R) -> R {
    let _no_suspend = enter_no_suspend();
    with_state_raw(f)
}

fn with_state_raw<R>(f: impl FnOnce(&mut WatchState) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(WatchState::default))
}

fn restore(aliases: &[usize]) {
    let mut old = 0u32;
    for &a in aliases {
        bump_protect(a, PAGE);
        unsafe { VirtualProtect(a as *const c_void, PAGE, PAGE_READWRITE, &mut old); }
        bump_protect(a, PAGE);
    }
}

fn prune_io(st: &mut WatchState, now: Instant) {
    st.sys_writes.retain(|&(_, _, until)| until > now);
    if st.sys_full_until.is_some_and(|u| u <= now) { st.sys_full_until = None; }
}

/// The system keeps STATUS_PENDING in the first field of the OVERLAPPED until the data is there.
fn unfinished(overlapped: usize) -> bool {
    let mut status = 0usize;
    // The title may have freed it after the read.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(), overlapped as *const c_void, std::ptr::addr_of_mut!(status).cast(),
            std::mem::size_of::<usize>(), std::ptr::null_mut(),
        )
    };
    ok != 0 && status == STATUS_PENDING as usize
}

fn record_write(st: &mut WatchState, bk: (usize, usize)) {
    let now = FRAME_TICK.load(Ordering::Relaxed);
    if st.write_hist.len() >= HOT_CAP {
        st.write_hist.retain(|_, &mut (last, _)| now.saturating_sub(last) <= HOT_WINDOW_FRAMES);
        if st.write_hist.len() >= HOT_CAP { st.write_hist.clear(); }
    }
    let e = st.write_hist.entry(bk).or_insert((now, 0));
    e.1 = if now.saturating_sub(e.0) <= HOT_WINDOW_FRAMES { e.1.saturating_add(1) } else { 1 };
    e.0 = now;
    if e.1 >= 3 {
        if st.hot_until.len() >= HOT_CAP {
            st.hot_until.retain(|_, &mut until| until > now);
            if st.hot_until.len() >= HOT_CAP { st.hot_until.clear(); }
        }
        st.hot_until.insert(bk, now + match e.1 { 3 => 4, 4 => 16, _ => 60 });
    }
}

/// Takes a page out of the watch while it is still read-only. The caller restores the returned
/// aliases afterwards, never before.
fn forget(st: &mut WatchState, bk: (usize, usize)) -> Option<Aliases> {
    let aliases = st.by_bk.remove(&bk)?;
    let g = st.gen_map.entry(bk).or_insert(0);
    *g = g.wrapping_add(1);
    STAMPS[stamp_slot(bk) as usize].fetch_add(1, Ordering::Release);
    fence(Ordering::SeqCst); // the protection must not change first
    Some(aliases)
}

/// The only way out of the watch for a single page. False if it is not watched.
fn unwatch_page(st: &mut WatchState, bk: (usize, usize)) -> bool {
    let Some(aliases) = forget(st, bk) else { return false };
    // Restore while STATE is held to avoid a race where page is neither watched nor RW.
    restore(&aliases.ours);
    for a in aliases.ours { st.by_va.remove(&a); }
    for a in aliases.titles { st.by_title_va.remove(&a); }
    true
}

/// As `unwatch_page`, for a write.
fn page_written(st: &mut WatchState, bk: (usize, usize)) -> bool {
    let watched = unwatch_page(st, bk);
    if watched { record_write(st, bk); }
    watched
}

fn unwatch_range_in(st: &mut WatchState, lo: usize, hi: usize) {
    let mut p = lo;
    while p < hi {
        if let Some(bk) = st.by_va.get(&p).copied() { page_written(st, bk); }
        let Some(n) = p.checked_add(PAGE) else { break };
        p = n;
    }
    WATCHED_COUNT.store(st.by_bk.len(), Ordering::Release);
}

fn is_writable(page: usize) -> bool {
    unsafe {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        VirtualQuery(page as *const c_void, &mut m, std::mem::size_of_val(&m)) != 0
            && m.State == MEM_COMMIT
            && matches!(m.Protect, 0x04 | 0x40)
    }
}

unsafe extern "system" fn veh(info: *mut EXCEPTION_POINTERS) -> i32 {
    let r = &*(*info).ExceptionRecord;
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r.NumberParameters < 2 || r.ExceptionInformation[0] != 1 {
        return 0;
    }
    let fp = (r.ExceptionInformation[1] as usize) & !(PAGE - 1);
    let again = with_state_raw(|st| {
        let watched = st.by_va.get(&fp).copied().is_some_and(|bk| page_written(st, bk));
        WATCHED_COUNT.store(st.by_bk.len(), Ordering::Release);
        // Another thread may have ended the watch since the fault. Ask while the lock is held:
        // after it the page can be watched again, which looks like a protection of the title.
        watched || is_writable(fp)
    });
    if again { -1 } else { 0 }
}

fn ensure_veh() {
    // Priority 0: run after `lazy.rs` (priority 1) so lazy pages commit normally.
    VEH_ONCE.call_once(|| unsafe { AddVectoredExceptionHandler(0, Some(veh)); });
}

/// Restores `PAGE_READWRITE` on every watched alias and invalidates all tokens. Always locks `STATE`.
pub(crate) fn unprotect_all() {
    with_state(|st| {
        if st.by_bk.is_empty() { return; }
        // Before the first page can be written, see `STAMPS`.
        WATCH_EPOCH.fetch_add(1, Ordering::Release);
        fence(Ordering::SeqCst);
        for (_, aliases) in st.by_bk.drain() { restore(&aliases.ours); }
        st.by_va.clear();
        st.by_title_va.clear();
        WATCHED_COUNT.store(0, Ordering::Release);
    });
}

/// The pages at `[lo, hi)` are about to lose this address. A file read that has not ended goes on
/// writing to them, and nobody knows where else they are seen, so no page is watched for a while.
pub(crate) fn before_unmap(lo: usize, hi: usize) {
    with_state(|st| {
        if st.reads.iter().any(|r| r.0 < hi && lo < r.1 && (r.2 == 0 || unfinished(r.2))) {
            let until = Instant::now() + IO_DEADLINE;
            st.sys_full_until = Some(st.sys_full_until.map_or(until, |u| u.max(until)));
        }
    });
}

/// Ends the watches that a change of the title's address space concerns, before it is made and
/// after the map epoch went up: of pages seen in `[lo, hi)`, where views or rights change, and of
/// pages in `backings` as (section, offset, length), which get another alias. All other pages
/// stay as they are, so their watches go on. `None` for too many or unknown backings.
pub(crate) fn before_map_change((lo, hi): (usize, usize), backings: Option<&[(usize, usize, usize)]>) {
    let (lo, hi) = (lo & !(PAGE - 1), hi.saturating_add(PAGE - 1) & !(PAGE - 1));
    let Some(backings) = backings else { return unprotect_all() };
    with_state(|st| {
        if st.by_bk.is_empty() { return; }
        let mut pages: Vec<(usize, usize)> = Vec::new();
        for map in [&st.by_va, &st.by_title_va] {
            if hi.saturating_sub(lo) / PAGE > map.len() {
                pages.extend(map.iter().filter(|(&va, _)| va >= lo && va < hi).map(|(_, &bk)| bk));
            } else {
                pages.extend((lo..hi).step_by(PAGE).filter_map(|va| map.get(&va)));
            }
        }
        for &(section, offset, len) in backings {
            let all = (offset..offset + len).step_by(PAGE).map(|at| (section, at));
            pages.extend(all.filter(|bk| st.by_bk.contains_key(bk)));
        }
        for bk in pages { unwatch_page(st, bk); }
        WATCHED_COUNT.store(st.by_bk.len(), Ordering::Release);
    });
}

/// Unprotects any watched page intersecting `[addr, addr + len)` before a synchronous host write.
pub(crate) fn before_kernel_write(addr: usize, len: usize) {
    if len == 0 || WATCHED_COUNT.load(Ordering::Acquire) == 0 { return; }
    let Some(end) = addr.checked_add(len) else { unprotect_all(); return; };
    with_state(|st| unwatch_range_in(st, addr & !(PAGE - 1), end.next_multiple_of(PAGE)));
}

/// Runs `f` while no page of `[addr, addr + len)` is watched and no thread can watch one, so
/// that it sees the protection that the title gave the pages. `f` must not write to them.
pub(super) fn unwatched<R>(addr: usize, len: usize, f: impl FnOnce() -> R) -> R {
    // Only 32-bit guest memory is ever watched.
    if WATCHED_COUNT.load(Ordering::Acquire) == 0 && !era32::active() { return f(); }
    with_state(|st| {
        if let (false, Some(end)) = (st.by_va.is_empty(), addr.checked_add(len)) {
            unwatch_range_in(st, addr & !(PAGE - 1), end.next_multiple_of(PAGE));
        }
        f()
    })
}

fn before_syscall_write_at(addr: usize, len: usize, now: Instant) {
    if len == 0 { return; }
    let Some(end) = addr.checked_add(len) else { unprotect_all(); return; };
    let (mut lo, mut hi, mut until) = (addr & !(PAGE - 1), end.next_multiple_of(PAGE), now + IO_DEADLINE);
    with_state(|st| {
        prune_io(st, now);
        unwatch_range_in(st, lo, hi);
        st.sys_writes.retain(|&(a, b, u)| {
            if a <= hi && lo <= b {
                lo = lo.min(a);
                hi = hi.max(b);
                until = until.max(u);
                false
            } else {
                true
            }
        });
        if st.sys_writes.len() >= IO_CAP {
            st.sys_full_until = Some(st.sys_full_until.map_or(until, |f| f.max(until)));
        } else {
            st.sys_writes.push((lo, hi, until));
        }
    });
}

/// Records an upcoming system-call write (possibly asynchronous) and unwatches intersecting pages.
pub(crate) fn before_syscall_write(addr: usize, len: usize) {
    before_syscall_write_at(addr, len, Instant::now());
}

/// A file read can write through locked pages, which no protection stops. Call it before the
/// read, and `read_returned` afterwards. The target is not watched until the read is done.
pub(crate) fn read_started(addr: usize, len: usize) {
    if era32::active() { with_state(|st| st.reads.push((addr, addr.saturating_add(len), 0))); }
}

/// `overlapped` is 0 if the read has ended, else it tells when that happens.
pub(crate) fn read_returned(addr: usize, len: usize, overlapped: usize) {
    if era32::active() { with_state(|st| end_read_call(st, addr, addr.saturating_add(len), overlapped)); }
}

fn end_read_call(st: &mut WatchState, lo: usize, hi: usize, overlapped: usize) {
    if let Some(i) = st.reads.iter().position(|&r| r == (lo, hi, 0)) { st.reads.swap_remove(i); }
    if overlapped != 0 {
        if st.reads.len() >= IO_CAP { st.reads.retain(|r| r.2 == 0 || unfinished(r.2)); }
        st.reads.push((lo, hi, overlapped));
    }
}

/// Reports `PAGE_READWRITE` to guest queries for pages that are `PAGE_READONLY` only because we watch them.
pub(crate) unsafe fn show_watched_protect(addr: usize, mbi: *mut MEMORY_BASIC_INFORMATION, n: usize) {
    if WATCHED_COUNT.load(Ordering::Acquire) == 0 || mbi.is_null() || n < std::mem::size_of::<MEMORY_BASIC_INFORMATION>() {
        return;
    }
    let (m, q) = (&mut *mbi, addr & !(PAGE - 1));
    if m.State == MEM_COMMIT && m.Protect == PAGE_READONLY && with_state(|st| st.by_va.contains_key(&q)) {
        m.Protect = PAGE_READWRITE;
    }
}

fn arm_pages_at(
    va: usize,
    len: usize,
    me: u64,
    info: Vec<((usize, usize), Vec<usize>)>,
    hash_fn: fn(&[u8]) -> u64,
    now: Instant,
) -> Option<WatchToken> {
    let end = va.checked_add(len)?;
    let (p_lo, p_hi) = (va & !(PAGE - 1), end.next_multiple_of(PAGE));
    ensure_veh();
    let cur = FRAME_TICK.load(Ordering::Relaxed);
    with_state(|st| {
        if era32::map_epoch() != me { return None; }
        prune_io(st, now);
        st.reads.retain(|r| r.2 == 0 || unfinished(r.2));
        if st.sys_full_until.is_some() { return None; }
        // Publish non-zero before the first VirtualProtect; always reconcile on every exit path.
        WATCHED_COUNT.store(st.by_bk.len() + 1, Ordering::Release);
        let result = (|| {
            let (mut pages, mut hot) = (Vec::with_capacity(info.len()), Vec::new());
            for (bk, aliases) in info {
                let in_io = aliases.iter().any(|&a| {
                    st.sys_writes.iter().any(|&(lo, hi, _)| a < hi && lo < a + PAGE)
                        || st.reads.iter().any(|&(lo, hi, _)| a < hi && lo < a + PAGE)
                });
                if in_io || st.hot_until.get(&bk).is_some_and(|&until| until > cur) {
                    if hot.len() >= MAX_HOT_PARTIAL { return None; }
                    let &pv = aliases.iter().find(|&&a| a >= p_lo && a < p_hi)?;
                    let (s_lo, s_hi) = (pv.max(va), (pv + PAGE).min(end));
                    let h = unsafe { hash_fn(std::slice::from_raw_parts(s_lo as *const u8, s_hi - s_lo)) };
                    hot.push((s_lo, s_hi - s_lo, h));
                    continue;
                }
                if !st.by_bk.contains_key(&bk) {
                    let (mut changed, mut ok) = (Vec::with_capacity(aliases.len()), true);
                    for &a in &aliases {
                        let mut old = 0u32;
                        bump_protect(a, PAGE);
                        let prot_ok = unsafe { VirtualProtect(a as *const c_void, PAGE, PAGE_READONLY, &mut old) };
                        bump_protect(a, PAGE);
                        if prot_ok == 0 {
                            ok = false;
                            break;
                        }
                        if old != PAGE_READWRITE && old != PAGE_READONLY {
                            let mut ign = 0u32;
                            bump_protect(a, PAGE);
                            unsafe { VirtualProtect(a as *const c_void, PAGE, old, &mut ign); }
                            bump_protect(a, PAGE);
                            ok = false;
                            break;
                        }
                        if old == PAGE_READWRITE { changed.push((a, old)); }
                    }
                    if !ok {
                        let mut ign = 0u32;
                        for (a, old) in changed {
                            bump_protect(a, PAGE);
                            unsafe { VirtualProtect(a as *const c_void, PAGE, old, &mut ign); }
                            bump_protect(a, PAGE);
                        }
                        return None;
                    }
                    let ours: Vec<usize> = changed.into_iter().map(|(a, _)| a).collect();
                    let titles: Vec<usize> = aliases.into_iter().filter(|a| !ours.contains(a)).collect();
                    for &a in &ours { st.by_va.insert(a, bk); }
                    for &a in &titles { st.by_title_va.insert(a, bk); }
                    st.by_bk.insert(bk, Aliases { ours, titles });
                }
                pages.push((bk, *st.gen_map.get(&bk).unwrap_or(&0)));
            }
            (!pages.is_empty()).then(|| WatchToken {
                map_epoch: me,
                watch_epoch: WATCH_EPOCH.load(Ordering::Acquire),
                slots: stamps_of(&pages),
                pages,
                hot,
            })
        })();
        WATCHED_COUNT.store(st.by_bk.len(), Ordering::Release);
        result
    })
}

/// Arms `PAGE_READONLY` across every known era32 alias of `[va, va + len)`.
pub(super) fn arm_range(va: usize, len: usize, hash_fn: fn(&[u8]) -> u64) -> Option<WatchToken> {
    if !enabled() || len == 0 { return None; }
    let _no_suspend = enter_no_suspend(); // also for the locks of `aliases_of_range`
    let me = era32::map_epoch();
    let info = era32::aliases_of_range(va, len);
    #[cfg(test)]
    let info = info.or_else(|| tests::plain_pages(va, len));
    let info = info?;
    if info.is_empty() { return None; }
    let tok = arm_pages_at(va, len, me, info, hash_fn, Instant::now())?;
    (era32::map_epoch() == me).then_some(tok)
}

#[cfg(test)]
pub(super) fn arm_for_test(va: usize, len: usize) -> Option<WatchToken> {
    if len == 0 { return None; }
    let end = va.checked_add(len)?;
    let info = (va & !(PAGE - 1)..end.next_multiple_of(PAGE))
        .step_by(PAGE)
        .map(|p| ((911, p), vec![p]))
        .collect();
    arm_pages_at(va, len, era32::map_epoch(), info, super::guest_bytes_hash, Instant::now())
}

/// True only if all calm pages stayed armed and unmodified and all cooling/IO slices kept their hash.
pub(super) fn is_clean(tok: &WatchToken, hash_fn: fn(&[u8]) -> u64) -> bool {
    // The caller may have read the pages just before. Those reads come first.
    fence(Ordering::Acquire);
    // `before_map_change` ends the watch of each page that a change of the address space concerns.
    // Nobody does that for the pages which are only compared, so they need the same epoch.
    if (!tok.hot.is_empty() && era32::map_epoch() != tok.map_epoch)
        || WATCH_EPOCH.load(Ordering::Acquire) != tok.watch_epoch
    {
        return false;
    }
    let ok = stamps_same(tok) || with_state(|st| {
        let ok = tok.pages.iter().all(|&(bk, g)| {
            st.by_bk.contains_key(&bk) && *st.gen_map.get(&bk).unwrap_or(&0) == g
        });
        if ok {
            // Another page of a slot has left. No stamp can move while the lock is held.
            for (s, seen) in &tok.slots {
                seen.store(STAMPS[*s as usize].load(Ordering::Relaxed), Ordering::Relaxed);
            }
        }
        ok
    });
    ok && tok.hot.iter().all(|&(va, len, exp)| unsafe {
        hash_fn(std::slice::from_raw_parts(va as *const u8, len)) == exp
    })
}

pub(super) fn on_frame() {
    FRAME_TICK.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn frame() -> u64 {
    FRAME_TICK.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE};

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn th(b: &[u8]) -> u64 {
        b.iter().fold(0u64, |h, &x| h.wrapping_mul(131).wrapping_add(x as u64))
    }

    unsafe fn raw_prot(p: usize) -> u32 {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(VirtualQuery(p as *const c_void, &mut m, std::mem::size_of_val(&m)), 0);
        m.Protect
    }

    unsafe fn alloc(n: usize) -> usize {
        let p = VirtualAlloc(std::ptr::null(), n * PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(p, 0);
        p
    }

    fn reset() {
        unprotect_all();
        FRAME_TICK.store(100, Ordering::Relaxed);
        with_state(|st| {
            st.write_hist.clear();
            st.hot_until.clear();
            st.gen_map.clear();
            st.sys_writes.clear();
            st.sys_full_until = None;
            st.reads.clear();
        });
    }

    /// Keeps the tests of this module away while another one uses the watch.
    pub(crate) fn lock() -> std::sync::MutexGuard<'static, ()> {
        let guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        guard
    }

    thread_local! { static PLAIN_PAGES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

    /// Lets `arm_range` take pages on this thread that no title has mapped.
    pub(in crate::hle::d3d11x) fn watch_plain_pages() {
        PLAIN_PAGES.with(|on| on.set(true));
    }

    pub(super) fn plain_pages(va: usize, len: usize) -> Option<Vec<((usize, usize), Vec<usize>)>> {
        let pages = (va & !(PAGE - 1)..(va + len).next_multiple_of(PAGE)).step_by(PAGE);
        PLAIN_PAGES.with(|on| on.get()).then(|| pages.map(|p| ((911, p), vec![p])).collect())
    }

    pub(in crate::hle::d3d11x) fn watch_pages(pages: &[usize]) {
        let info = pages.iter().map(|&p| ((910, p), vec![p])).collect();
        arm_pages_at(pages[0], pages.len() * PAGE, era32::map_epoch(), info, th, Instant::now());
    }

    /// Forgets which pages were written often, as those are not watched for a while.
    pub(in crate::hle::d3d11x) fn rest() {
        with_state(|st| { st.write_hist.clear(); st.hot_until.clear(); });
    }

    /// Watches the pages of `[va, va + len)`, given as (page, all of its aliases).
    pub(crate) fn watch_aliases(va: usize, len: usize, info: Vec<((usize, usize), Vec<usize>)>) -> Option<WatchToken> {
        rest();
        arm_pages_at(va, len, era32::map_epoch(), info, th, Instant::now())
    }

    pub(crate) fn still_clean(tok: &WatchToken) -> bool {
        is_clean(tok, th)
    }

    /// Changes when a test on another thread maps guest memory, which can end every watch.
    pub(in crate::hle::d3d11x) fn epochs() -> (u64, u64) {
        with_state(|_| (era32::map_epoch(), WATCH_EPOCH.load(Ordering::Acquire)))
    }

    #[test]
    fn write_fault_restores_rw_aliases_and_keeps_readonly_alias() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        unsafe {
            let b = alloc(3);
            let (a0, a1, ro, mut old) = (b, b + PAGE, b + 2 * PAGE, 0u32);
            assert_ne!(VirtualProtect(ro as *const c_void, PAGE, PAGE_READONLY, &mut old), 0);
            let tok = arm_pages_at(a0, PAGE, era32::map_epoch(), vec![((900, 0), vec![a0, a1, ro])], th, Instant::now()).unwrap();
            assert_eq!((raw_prot(a0), raw_prot(a1), raw_prot(ro)), (PAGE_READONLY, PAGE_READONLY, PAGE_READONLY));
            (a0 as *mut u8).write_volatile(0x42);
            assert_eq!((a0 as *const u8).read_volatile(), 0x42);
            assert_eq!((raw_prot(a0), raw_prot(a1), raw_prot(ro)), (PAGE_READWRITE, PAGE_READWRITE, PAGE_READONLY));
            assert!(!is_clean(&tok, th));
            assert_ne!(VirtualFree(b as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn isolated_write_skips_cooldown_and_hot_page_allows_partial_watch() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        unsafe {
            let b = alloc(2);
            let (p0, p1, me, now) = (b, b + PAGE, era32::map_epoch(), Instant::now());
            for v in [1u8, 2, 3] {
                let t = arm_pages_at(p0, PAGE, me, vec![((901, 0), vec![p0])], th, now).unwrap();
                (p0 as *mut u8).write_volatile(v);
                assert!(!is_clean(&t, th));
            }
            assert!(arm_pages_at(p0, PAGE, me, vec![((901, 0), vec![p0])], th, now).is_none());
            let tp = arm_pages_at(p0, 2 * PAGE, me, vec![((901, 0), vec![p0]), ((901, PAGE), vec![p1])], th, now).unwrap();
            assert_eq!((raw_prot(p0), raw_prot(p1)), (PAGE_READWRITE, PAGE_READONLY));
            assert!(is_clean(&tp, th));
            (p0 as *mut u8).write_volatile(9);
            assert!(!is_clean(&tp, th));
            unprotect_all();
            assert_ne!(VirtualFree(b as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    /// Write faults on `RACE_PAGE` that `veh` left to the title.
    static PASSED_ON: AtomicUsize = AtomicUsize::new(0);
    static RACE_PAGE: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn title_handler(info: *mut EXCEPTION_POINTERS) -> i32 {
        let r = &*(*info).ExceptionRecord;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r.NumberParameters < 2
            || r.ExceptionInformation[1] & !(PAGE - 1) != RACE_PAGE.load(Ordering::Relaxed)
        {
            return 0;
        }
        PASSED_ON.fetch_add(1, Ordering::Relaxed);
        -1
    }

    #[test]
    fn title_never_gets_the_fault_of_a_page_that_is_watched_again() {
        use windows_sys::Win32::System::Diagnostics::Debug::RemoveVectoredExceptionHandler;
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        unsafe {
            let p = alloc(1);
            RACE_PAGE.store(p, Ordering::Relaxed);
            ensure_veh();
            let last = AddVectoredExceptionHandler(0, Some(title_handler));
            assert!(!last.is_null());
            let (until, watches) = (Instant::now() + Duration::from_millis(700), AtomicUsize::new(0));
            std::thread::scope(|s| {
                for i in 0..3 {
                    s.spawn(move || while Instant::now() < until { ((p + i) as *mut u8).write_volatile(1); });
                }
                s.spawn(|| while Instant::now() < until {
                    if arm_page(0, &[p]).is_some() { watches.fetch_add(1, Ordering::Relaxed); }
                });
            });
            unprotect_all();
            RemoveVectoredExceptionHandler(last);
            RACE_PAGE.store(0, Ordering::Relaxed);
            assert!(watches.load(Ordering::Relaxed) > 100);
            assert_eq!(PASSED_ON.load(Ordering::Relaxed), 0, "of {watches:?} watches");
            assert_ne!(VirtualFree(p as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    /// Runs `f` until it returns `Some`. Other tests can end a watch or raise a stamp at any
    /// moment, so what needs an untouched watch gets several tries.
    fn retry(mut f: impl FnMut() -> Option<()>) {
        for _ in 0..200 {
            reset();
            if f().is_some() {
                unprotect_all();
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("the watch never lasted");
    }

    /// Watches one page of section 906 through all of its aliases.
    fn arm_page(offset: usize, aliases: &[usize]) -> Option<WatchToken> {
        rest();
        let info = vec![((906, offset), aliases.to_vec())];
        arm_pages_at(aliases[0], PAGE, era32::map_epoch(), info, th, Instant::now())
    }

    /// Clean, and known without the lock.
    fn clean_at_once(tok: &WatchToken) -> Option<()> {
        (stamps_same(tok) && is_clean(tok, th)).then_some(())
    }

    #[test]
    fn check_without_lock_sees_every_way_out_of_the_watch() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let b = alloc(2);
            let alias = b + PAGE;
            let ways: [(&str, &dyn Fn()); 6] = [
                ("write", &|| (b as *mut u8).write_volatile(1)),
                ("write through an alias", &|| (alias as *mut u8).write_volatile(1)),
                ("kernel write", &|| before_kernel_write(b + 8, 8)),
                ("system call", &|| before_syscall_write(alias + 8, 8)),
                ("protection query", &|| unwatched(b, 8, || ())),
                ("end of all watches", &unprotect_all),
            ];
            for (name, leave) in ways {
                retry(|| {
                    let old = arm_page(0, &[b, alias])?;
                    clean_at_once(&old)?;
                    leave();
                    assert!(!is_clean(&old, th), "{name}");
                    assert_eq!((raw_prot(b), raw_prot(alias)), (PAGE_READWRITE, PAGE_READWRITE), "{name}");
                    // A new watch of the page doesn't make the old token clean.
                    with_state(|st| st.sys_writes.clear());
                    let new = arm_page(0, &[b, alias])?;
                    for _ in 0..2 { assert!(!is_clean(&old, th), "{name}"); }
                    clean_at_once(&new)
                });
            }
            assert_ne!(VirtualFree(b as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn a_page_is_not_clean_before_it_gets_writable() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let b = alloc(1);
            retry(|| {
                let tok = arm_page(0, &[b])?;
                let (tx, rx) = std::sync::mpsc::channel();
                let ask = |tx: std::sync::mpsc::Sender<bool>| { let _ = tx.send(is_clean(&tok, th)); };
                std::thread::scope(|s| {
                    with_state(|st| {
                        if !stamps_same(&tok) { return None; }
                        // The lock is held here, so the other thread has to do without it.
                        let first = tx.clone();
                        s.spawn(|| ask(first));
                        let clean = rx.recv_timeout(Duration::from_secs(20)).expect("waits for the lock");
                        let aliases = forget(st, (906, 0))?;
                        assert_eq!(raw_prot(b), PAGE_READONLY);
                        s.spawn(|| ask(tx));
                        // It needs the lock now, or it says no at once.
                        assert_ne!(rx.recv_timeout(Duration::from_millis(20)), Ok(true));
                        assert!(!stamps_same(&tok));
                        restore(&aliases.ours);
                        for a in aliases.ours { st.by_va.remove(&a); }
                        WATCHED_COUNT.store(st.by_bk.len(), Ordering::Release);
                        clean.then_some(())
                    })
                })?;
                assert!(!is_clean(&tok, th) && rx.try_iter().all(|clean| !clean));
                Some(())
            });
            assert_ne!(VirtualFree(b as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn pages_of_one_slot_only_cost_each_other_a_check() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(stamp_slot((906, 0)), stamp_slot((906, PAGE)));
        assert_ne!(stamp_slot((906, 0)), stamp_slot((906, 1 << 16)));
        unsafe {
            let b = alloc(2);
            let (p0, p1) = (b, b + PAGE);
            retry(|| {
                let (t0, t1) = (arm_page(0, &[p0])?, arm_page(PAGE, &[p1])?);
                clean_at_once(&t0)?;
                clean_at_once(&t1)?;
                (p1 as *mut u8).write_volatile(1);
                assert!(!is_clean(&t1, th));
                if stamps_same(&t0) { return None; }
                // The check under the lock takes the new stamp over, but only if all is clean.
                if !is_clean(&t0, th) { return None; }
                clean_at_once(&t0)?;
                assert!(!is_clean(&t1, th));
                (p0 as *mut u8).write_volatile(1);
                assert!(!is_clean(&t0, th));
                Some(())
            });
            assert_ne!(VirtualFree(b as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn a_map_change_ends_only_the_watches_it_concerns() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let (b, mut old) = (alloc(5), 0u32);
            let at = |i: usize| b + i * PAGE;
            assert_ne!(VirtualProtect(at(3) as *const c_void, PAGE, PAGE_READONLY, &mut old), 0);
            // Page 0 has two aliases, page 1 another one that the title made read-only.
            let info = || [((906, 0), vec![at(0), at(1)]), ((906, PAGE), vec![at(2), at(3)]), ((906, 2 * PAGE), vec![at(4)])];
            type Change = ((usize, usize), Vec<(usize, usize, usize)>, [bool; 3]);
            let changes: [Change; 8] = [
                ((0, 0), vec![], [true, true, true]),
                ((at(1), at(1) + 1), vec![], [false, true, true]),
                ((at(2), at(3)), vec![], [true, false, true]),
                ((at(3) + 8, at(3) + 16), vec![], [true, false, true]),
                ((at(1), at(5)), vec![], [false, false, false]),
                ((0, usize::MAX), vec![], [false, false, false]),
                ((0, 0), vec![(906, PAGE, PAGE), (907, 0, PAGE)], [true, false, true]),
                ((0, 0), vec![(906, 0, 16 * PAGE)], [false, false, false]),
            ];
            for (range, backings, stays) in changes {
                retry(|| {
                    rest();
                    let arm = |page: ((usize, usize), Vec<usize>)| {
                        let mut t = arm_pages_at(page.1[0], PAGE, era32::map_epoch(), vec![page], th, Instant::now())?;
                        t.map_epoch = 0; // a change has been made since
                        Some(t)
                    };
                    let [p0, p1, p2] = info();
                    let toks = [arm(p0)?, arm(p1)?, arm(p2)?];
                    for t in &toks { clean_at_once(t)?; }
                    before_map_change(range, Some(&backings));
                    let clean = [0, 1, 2].map(|i| is_clean(&toks[i], th));
                    // (another test can end a watch, but nothing begins one)
                    for i in 0..3 { assert!(!clean[i] || stays[i], "{range:x?} {backings:?} page {i}"); }
                    let rights = [0, 1, 2, 3, 4].map(|i| raw_prot(at(i)));
                    assert_eq!(rights[3], PAGE_READONLY);
                    for (i, page) in [(0, 0), (1, 0), (2, 1), (4, 2)] {
                        if !stays[page] { assert_eq!(rights[i], PAGE_READWRITE, "{range:x?} {backings:?} alias {i}"); }
                    }
                    (clean == stays).then_some(())
                });
            }
            retry(|| {
                let t = arm_page(0, &[b])?;
                before_map_change((0, 0), None);
                assert!(!is_clean(&t, th));
                assert_eq!(raw_prot(b), PAGE_READWRITE);
                // A page that is only compared can be another one after a change.
                with_state(|st| st.hot_until.insert((906, PAGE), u64::MAX));
                let info = vec![((906, 0), vec![at(0)]), ((906, PAGE), vec![at(1)])];
                let mut t = arm_pages_at(b, 2 * PAGE, era32::map_epoch(), info, th, Instant::now())?;
                clean_at_once(&t)?;
                t.map_epoch = 0;
                assert!(!is_clean(&t, th));
                Some(())
            });
            assert_ne!(VirtualFree(b as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn a_token_with_too_many_slots_is_checked_under_the_lock() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let pages = |n: usize| -> Vec<_> { (0..n).map(|i| ((907, i << 16), 0)).collect() };
        assert_eq!(stamps_of(&pages(MAX_TOKEN_SLOTS)).len(), MAX_TOKEN_SLOTS);
        assert!(stamps_of(&pages(MAX_TOKEN_SLOTS + 1)).is_empty());
        unsafe {
            let b = alloc(1);
            retry(|| {
                let mut tok = arm_page(0, &[b])?;
                tok.slots.clear();
                if !is_clean(&tok, th) { return None; }
                assert!(!stamps_same(&tok));
                (b as *mut u8).write_volatile(1);
                assert!(!is_clean(&tok, th));
                Some(())
            });
            assert_ne!(VirtualFree(b as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn a_hot_page_is_compared_while_the_stamps_are_the_same() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let b = alloc(2);
            let (calm, hot) = (b, b + PAGE);
            retry(|| {
                with_state(|st| st.hot_until.insert((906, PAGE), u64::MAX));
                let info = vec![((906, 0), vec![calm]), ((906, PAGE), vec![hot])];
                let tok = arm_pages_at(b, 2 * PAGE, era32::map_epoch(), info, th, Instant::now())?;
                assert!(!tok.fully_watched());
                clean_at_once(&tok)?;
                let byte = hot as *mut u8;
                byte.write_volatile(byte.read().wrapping_add(1));
                assert!(!is_clean(&tok, th));
                stamps_same(&tok).then_some(())
            });
            assert_ne!(VirtualFree(b as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn virtual_query_and_xmem_query_see_original_protection_on_watched_page() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        unsafe {
            let b = alloc(2);
            let (w, ro, mut old) = (b, b + PAGE, 0u32);
            assert_ne!(VirtualProtect(ro as *const c_void, PAGE, PAGE_READONLY, &mut old), 0);
            let _t = arm_pages_at(w, PAGE, era32::map_epoch(), vec![((902, 0), vec![w])], th, Instant::now()).unwrap();
            assert_eq!((raw_prot(w), raw_prot(ro)), (PAGE_READONLY, PAGE_READONLY));
            let (mut m, mut xm): (MEMORY_BASIC_INFORMATION, [usize; 8]) = (std::mem::zeroed(), [0; 8]);
            let sz = std::mem::size_of_val(&m);
            let me = windows_sys::Win32::System::Threading::GetCurrentProcess();
            assert_ne!(crate::hle::kernelx::VirtualQuery(w as *const c_void, &mut m, sz), 0);
            assert_eq!(m.Protect, PAGE_READWRITE);
            assert_ne!(crate::hle::kernelx::VirtualQueryEx(me, w as *const c_void, &mut m, sz), 0);
            assert_eq!(m.Protect, PAGE_READWRITE);
            assert_ne!(crate::hle::kernelx::XMemVirtualQuery(me, w as *const c_void, xm.as_mut_ptr().cast()), 0);
            assert_eq!((*(xm.as_ptr() as *const MEMORY_BASIC_INFORMATION)).Protect, PAGE_READWRITE);
            assert_ne!(crate::hle::kernelx::VirtualQuery(ro as *const c_void, &mut m, sz), 0);
            assert_eq!(m.Protect, PAGE_READONLY);
            unprotect_all();
            assert_ne!(VirtualFree(b as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn read_file_into_watched_page_succeeds_and_invalidates_token() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::Storage::FileSystem::{CreateFileW, ReadFile, FILE_GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING};
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        unsafe {
            let path = std::env::temp_dir().join(format!("ucl_tex_watch_rf_{}.bin", std::process::id()));
            let payload = b"watched-readfile-ok";
            std::fs::write(&path, payload).unwrap();
            let wide: Vec<u16> = path.to_string_lossy().encode_utf16().chain([0]).collect();
            let h = CreateFileW(wide.as_ptr(), FILE_GENERIC_READ, FILE_SHARE_READ, std::ptr::null(), OPEN_EXISTING, 0, std::ptr::null_mut());
            assert_ne!(h, INVALID_HANDLE_VALUE);
            let buf = alloc(1);
            let tok = arm_pages_at(buf, PAGE, era32::map_epoch(), vec![((903, 0), vec![buf])], th, Instant::now()).unwrap();
            assert_eq!(raw_prot(buf), PAGE_READONLY);
            crate::hle::kernelx::lazy::ensure(buf, payload.len());
            let mut got = 0u32;
            let ok = ReadFile(h, buf as *mut u8, payload.len() as u32, &mut got, std::ptr::null_mut());
            CloseHandle(h);
            let _ = std::fs::remove_file(&path);
            assert_ne!(ok, 0);
            assert_eq!(got as usize, payload.len());
            assert_eq!(std::slice::from_raw_parts(buf as *const u8, payload.len()), payload);
            assert!(!is_clean(&tok, th));
            assert_ne!(VirtualFree(buf as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn target_of_a_file_read_is_not_watched_until_the_read_is_done() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        unsafe {
            let b = alloc(1);
            // Long after `IO_DEADLINE`.
            let later = Instant::now() + 100 * IO_DEADLINE;
            let arm = || arm_pages_at(b, PAGE, era32::map_epoch(), vec![((905, 0), vec![b])], th, later).is_some();
            let mut overlapped = [STATUS_PENDING as usize, 0, 0, 0];
            let ov = overlapped.as_mut_ptr();
            with_state(|st| st.reads.push((b + 8, b + 24, 0)));
            assert!(!arm());
            with_state(|st| end_read_call(st, b + 8, b + 24, ov as usize));
            assert!(!arm());
            ov.write_volatile(0);
            assert!(arm());
            // Its pages can be seen elsewhere when they lose their address before it is done.
            let (lo, hi) = (b + 64 * PAGE, b + 65 * PAGE);
            for (overlapped, status) in [(0, 0), (ov as usize, STATUS_PENDING as usize), (ov as usize, 0)] {
                ov.write_volatile(status);
                with_state(|st| st.reads.push((lo, hi, overlapped)));
                before_unmap(hi, hi + PAGE);
                assert!(with_state(|st| st.sys_full_until.is_none()));
                before_unmap(lo + 8, lo + 16);
                assert_eq!(with_state(|st| st.sys_full_until.take().is_some()), overlapped == 0 || status != 0);
                with_state(|st| st.reads.clear());
            }
            // A read that ended with the call leaves nothing behind.
            with_state(|st| st.reads.push((b, b + 8, 0)));
            with_state(|st| end_read_call(st, b, b + 8, 0));
            assert!(with_state(|st| st.reads.is_empty()));
            unprotect_all();
            assert_ne!(VirtualFree(b as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn syscall_write_blocks_arm_via_alias_until_deadline_and_catches_completion() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        unsafe {
            let b = alloc(3);
            let (a0, a1, p1, me, t0) = (b, b + PAGE, b + 2 * PAGE, era32::map_epoch(), Instant::now());
            // Recorded when WATCHED_COUNT == 0.
            before_syscall_write_at(a1, 64, t0);
            assert!(arm_pages_at(a0, PAGE, me, vec![((904, 0), vec![a0, a1])], th, t0).is_none());
            let tp = arm_pages_at(a1, 2 * PAGE, me, vec![((904, 0), vec![a0, a1]), ((904, PAGE), vec![p1])], th, t0).unwrap();
            assert_eq!((raw_prot(a0), raw_prot(a1), raw_prot(p1)), (PAGE_READWRITE, PAGE_READWRITE, PAGE_READONLY));
            assert!(is_clean(&tp, th));
            (a1 as *mut u8).write_volatile(0x77);
            assert!(!is_clean(&tp, th));
            unprotect_all();
            let ok = arm_pages_at(a0, PAGE, me, vec![((904, 0), vec![a0, a1])], th, t0 + IO_DEADLINE + Duration::from_secs(1)).unwrap();
            assert_eq!((raw_prot(a0), raw_prot(a1)), (PAGE_READONLY, PAGE_READONLY));
            assert!(is_clean(&ok, th));
            unprotect_all();
            assert_ne!(VirtualFree(b as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }
}

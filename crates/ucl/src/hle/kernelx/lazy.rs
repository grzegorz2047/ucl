//! Physical pages mapped into the title's own reservations, committed on first use.
//!
//! A title maps its physical pages wherever it reserved address space and places resources
//! there – render targets and depth buffers too, which on the PC live in video memory
//! (`d3d12x::vram`); the CPU never touches those pages. Committed at map time they doubled
//! that memory (a retail game: 5.4 GB of mapped pages next to its video-memory targets, past
//! the system's commit). So a page whose contents are still zero is mapped as reserved address
//! space only: the CPU's first access faults, the page is committed (zeros, as the page holds)
//! and the access goes on. Kernel calls do not fault in the title – they fail – so the buffers
//! of the file calls UCL routes, and DirectStorage's destinations, are committed first
//! (`ensure`).
//!
//! The CPU copy of the sparse windows (`d3d12x::sparse::alloc_lazy`, `UCL_SPARSE_LAZY_CPU=1`)
//! is committed the same way, in a set of its own: its pages are not physical pages, and the
//! code that maps those (`unmap_away`, `move_away`) reads a page of `phys` that is still marked
//! as one that was never used. A page of either set is reserved in full until it is committed
//! (and unmarked) as a whole: whoever commits or decommits a part of one commits it first
//! (`ensure`) or unmarks it (`unmark_sparse`).
//!
//! Fail-fast: a lazy page the title or UCL is about to use that cannot be committed,
//! even after the attempt to free UCL's ballast (`alloc_guard`),
//! ends the process with a log line. The memory it stands for was promised to the title when it
//! committed it; going on would hand it a page that faults where it expects zeros, or silently
//! drop a write. On the PS5 going on is worse: Wine's commit fails there only after it has
//! booked the page as committed, so the page looks writable and every write to it faults again,
//! forever (a DirectStorage copy spun so, holding `AWAY`, and froze the title).

mod commit_evidence;

use std::collections::BTreeSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Once, OnceLock, RwLock};
use std::time::{Duration, Instant};

#[cfg(test)]
use windows_sys::Win32::Foundation::ERROR_NOT_ENOUGH_MEMORY;
use windows_sys::Win32::Foundation::{GetLastError, EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows_sys::Win32::System::Memory::{
    VirtualAlloc, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
};

pub(crate) const PAGE: usize = 0x1_0000;
const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// The status the process ends with when a lazy page cannot be committed.
pub(super) const COMMIT_FAILED_STATUS: i32 = 0xE0DE_0C01u32 as i32;

/// The pages (64 KiB) mapped or committed but not committed yet:
/// - `phys`: physical pages mapped away (`AWAY.at`) into plain reservations (non-sparse).
/// - `sparse`: sparse-window CPU backing pages not owned by `AWAY` (`alloc_lazy`, `commit_sparse`,
///   lazy sparse homes, and `sparse_phys` pages detached by `FreeTitlePhysicalPages`).
/// - `sparse_phys`: physical pages mapped away (`AWAY.at`) into sparse windows when
///   `UCL_SPARSE_LAZY_CPU=1`. Kept disjoint from `sparse` so backing decommits (`unmark_sparse`)
///   never strip `AWAY` ownership, while sparse OS/read/write gates see `sparse ∪ sparse_phys`.
struct Sets {
    phys: BTreeSet<usize>,
    sparse: BTreeSet<usize>,
    sparse_phys: BTreeSet<usize>,
}

static LAZY: RwLock<Sets> = RwLock::new(Sets {
    phys: BTreeSet::new(),
    sparse: BTreeSet::new(),
    sparse_phys: BTreeSet::new(),
});
/// Set once any sparse page has been marked: the queries below answer without the lock until then.
static SPARSE_USED: AtomicBool = AtomicBool::new(false);
/// Exact count of currently marked lazy sparse pages (`sparse.len() + sparse_phys.len()`), updated
/// atomically before every `LAZY.write()` guard releases so hot submit loops skip `LAZY.read()`
/// completely whenever no sparse page is currently lazy-marked.
static SPARSE_MARKED_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Sparse pages committed so far: by their first use (a fault: the title's or UCL's access), and
/// by `ensure` (before a kernel call or one of UCL's writes).
static SPARSE_FIRST_USE: AtomicU64 = AtomicU64::new(0);
static SPARSE_ENSURED: AtomicU64 = AtomicU64::new(0);

struct LazyWriteGuard(std::sync::RwLockWriteGuard<'static, Sets>);

impl std::ops::Deref for LazyWriteGuard {
    type Target = Sets;
    #[inline]
    fn deref(&self) -> &Sets {
        &self.0
    }
}

impl std::ops::DerefMut for LazyWriteGuard {
    #[inline]
    fn deref_mut(&mut self) -> &mut Sets {
        &mut self.0
    }
}

impl Drop for LazyWriteGuard {
    fn drop(&mut self) {
        let count = self.0.sparse.len() + self.0.sparse_phys.len();
        SPARSE_MARKED_COUNT.store(count, Ordering::Release);
        if count > 0 {
            SPARSE_USED.store(true, Ordering::Release);
        }
    }
}

fn read() -> std::sync::RwLockReadGuard<'static, Sets> {
    LAZY.read().unwrap_or_else(|e| e.into_inner())
}

fn write() -> LazyWriteGuard {
    LazyWriteGuard(LAZY.write().unwrap_or_else(|e| e.into_inner()))
}

/// Whether a page can have been committed on first use so far, so that a read can commit one.
pub(crate) fn in_use() -> bool {
    INSTALLED.load(Ordering::Acquire)
}

static INSTALLED: AtomicBool = AtomicBool::new(false);

pub(super) fn install() {
    static ONCE: Once = Once::new();
    INSTALLED.store(true, Ordering::Release);
    ONCE.call_once(|| unsafe {
        super::page_log::reserve();
        AddVectoredExceptionHandler(1, Some(handler));
    });
}

static SPARSE_CPU: OnceLock<bool> = OnceLock::new();

fn sparse_cpu_setting() -> Option<&'static str> {
    static SETTING: OnceLock<Option<String>> = OnceLock::new();
    SETTING.get_or_init(|| std::env::var("UCL_SPARSE_LAZY_CPU").ok()).as_deref()
}

/// Keep the existing explicit switch on every host. Only an absent setting follows the adapter.
pub(super) fn sparse_cpu_policy(setting: Option<&str>, ps5: bool) -> bool {
    setting.map_or(ps5, |v| v.trim() == "1")
}

/// Latch before publishing the device and running the title. On PS5 the unused CPU copy of
/// GPU-written sparse pages competes with the GPU for the same direct memory.
pub(crate) fn init_sparse_cpu(ps5: bool) {
    SPARSE_CPU.get_or_init(|| {
        let setting = sparse_cpu_setting();
        let on = sparse_cpu_policy(setting, ps5);
        if ps5 && setting.is_none() {
            crate::xlog_info!("kernelx::lazy: sparse CPU pages committed on first use (PS5 default, UCL_SPARSE_LAZY_CPU=0 disables)");
        } else if on {
            crate::xlog_info!("kernelx::lazy: the sparse windows' title memory is committed on first use (UCL_SPARSE_LAZY_CPU=1)");
        }
        on
    });
}

pub(crate) fn sparse_cpu_enabled() -> bool {
    #[cfg(test)]
    match SPARSE_CPU_FOR_TESTS.with(|c| c.get()) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    // A pre-device query must not latch the non-PS5 default before adapter selection.
    SPARSE_CPU.get().copied().unwrap_or_else(|| sparse_cpu_policy(sparse_cpu_setting(), false))
}

#[cfg(test)]
thread_local! {
    /// Tests: `sparse_cpu_enabled` answers `Some(on)` on the calling thread, or reads the
    /// environment again (`None`). Thread-local so parallel test threads do not clobber each other.
    static SPARSE_CPU_FOR_TESTS: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn set_sparse_cpu_for_tests(on: Option<bool>) {
    SPARSE_CPU_FOR_TESTS.with(|c| c.set(on.map_or(0, |on| if on { 1 } else { 2 })));
}

/// Time limit for view reclamation on commit paths that can return an error to the title.
pub(super) const RECLAIM_ERROR_LIMIT: Duration = Duration::from_millis(100);
/// Time limit for view reclamation on commit paths whose alternative is ending the process.
/// Extended under `cfg(test)` so scheduling stalls on loaded test machines do not abort the test binary.
#[cfg(not(test))]
pub(crate) const RECLAIM_FATAL_LIMIT: Duration = Duration::from_secs(2);
#[cfg(test)]
pub(crate) const RECLAIM_FATAL_LIMIT: Duration = Duration::from_secs(60);

#[cfg(test)]
thread_local! {
    /// Tests: optional per-thread override for `reclaim_error_limit()` so multi-pass worker tests
    /// can raise the 100 ms outer error limit on loaded test machines.
    static RECLAIM_ERROR_LIMIT_OVERRIDE: std::cell::Cell<Option<Duration>> = const { std::cell::Cell::new(None) };
    /// Tests: optional per-thread override for `reclaim_fatal_limit()` so time-limit expiry tests
    /// can verify fatal-path deadlines without shortening the limit for unrelated tests.
    static RECLAIM_FATAL_LIMIT_OVERRIDE: std::cell::Cell<Option<Duration>> = const { std::cell::Cell::new(None) };
    /// Tests: optional per-thread override for `ErrorReclaimLoop`'s wall-clock cap so timing tests
    /// can scale hold, limit, and wall cap together without relying on tight scheduling slack.
    static RECLAIM_WALL_CAP_OVERRIDE: std::cell::Cell<Option<Duration>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) struct ReclaimWallCapGuard(Option<Duration>);

#[cfg(test)]
impl Drop for ReclaimWallCapGuard {
    fn drop(&mut self) {
        RECLAIM_WALL_CAP_OVERRIDE.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(crate) fn set_reclaim_wall_cap_for_test(cap: Duration) -> ReclaimWallCapGuard {
    let prev = RECLAIM_WALL_CAP_OVERRIDE.with(|c| c.replace(Some(cap)));
    ReclaimWallCapGuard(prev)
}

#[cfg(test)]
pub(crate) struct ReclaimErrorLimitGuard(Option<Duration>);

#[cfg(test)]
impl Drop for ReclaimErrorLimitGuard {
    fn drop(&mut self) {
        RECLAIM_ERROR_LIMIT_OVERRIDE.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(crate) fn set_reclaim_error_limit_for_test(limit: Duration) -> ReclaimErrorLimitGuard {
    let prev = RECLAIM_ERROR_LIMIT_OVERRIDE.with(|c| c.replace(Some(limit)));
    ReclaimErrorLimitGuard(prev)
}

#[inline]
pub(crate) fn reclaim_error_limit() -> Duration {
    #[cfg(test)]
    if let Some(d) = RECLAIM_ERROR_LIMIT_OVERRIDE.with(|c| c.get()) {
        return d;
    }
    RECLAIM_ERROR_LIMIT
}

#[cfg(test)]
pub(crate) struct ReclaimFatalLimitGuard(Option<Duration>);

#[cfg(test)]
impl Drop for ReclaimFatalLimitGuard {
    fn drop(&mut self) {
        RECLAIM_FATAL_LIMIT_OVERRIDE.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(crate) fn set_reclaim_fatal_limit_for_test(limit: Duration) -> ReclaimFatalLimitGuard {
    let prev = RECLAIM_FATAL_LIMIT_OVERRIDE.with(|c| c.replace(Some(limit)));
    ReclaimFatalLimitGuard(prev)
}

#[inline]
pub(crate) fn reclaim_fatal_limit() -> Duration {
    #[cfg(test)]
    if let Some(d) = RECLAIM_FATAL_LIMIT_OVERRIDE.with(|c| c.get()) {
        return d;
    }
    RECLAIM_FATAL_LIMIT
}

/// Shared deadline tracker for view-reclaim loops (`commit_cpu_alloc`, `commit_cpu_with_away`,
/// `map_pages` move loop, and `commit_or_reclaim_then_ballast`): counts `limit` from when the
/// worker acquires `STATE` by crediting pre-`STATE` wait back into `work_deadline`, while capping
/// total wall-clock time at `max(400 ms, limit + 300 ms)` and forwarding the remaining wall cap
/// into each `reclaim_views_for_commit_timed` call.
pub(super) struct ErrorReclaimLoop {
    work_deadline: Instant,
    wall_deadline: Instant,
}

impl ErrorReclaimLoop {
    pub(super) fn start(limit: Duration) -> Self {
        let now = Instant::now();
        let wall_cap = if limit <= Duration::from_millis(100) {
            Duration::from_millis(400)
        } else {
            limit.saturating_add(Duration::from_millis(300))
        };
        #[cfg(test)]
        let wall_cap = RECLAIM_WALL_CAP_OVERRIDE.with(|c| c.get()).unwrap_or(wall_cap);
        Self {
            work_deadline: now + limit,
            wall_deadline: now + wall_cap,
        }
    }

    pub(super) fn remaining(&self) -> Option<(Duration, Duration)> {
        let now = Instant::now();
        let work_rem = self.work_deadline.checked_duration_since(now).filter(|d| !d.is_zero())?;
        let wall_rem = self.wall_deadline.checked_duration_since(now).filter(|d| !d.is_zero())?;
        Some((work_rem.min(wall_rem), wall_rem))
    }

    pub(super) fn credit_state_wait(&mut self, state_wait: Duration) {
        if !state_wait.is_zero() {
            self.work_deadline = (self.work_deadline + state_wait).min(self.wall_deadline);
        }
    }
}

/// A lazy page could not be committed: log it and end the process (see the module's notes).
/// Takes no lock: callers release `LAZY` before calling this.
#[cold]
pub(crate) fn commit_failed(at: usize, len: usize, err: u32, what: impl std::fmt::Display) -> ! {
    // (first from a buffer on the stack: the heap may be out of memory too)
    crate::alloc_guard::say(format_args!(
        "ucl: kernelx::lazy: committing {len:#x} bytes at {at:#x} ({what}) failed (error {err}): required page unavailable – ending the process
"
    ));
    crate::xlog_error!(
        "kernelx::lazy: committing {len:#x} bytes at {at:#x} ({what}) failed (error {err}): required page unavailable – ending the process ({} lazy sparse pages committed by first use and {} before writes so far)",
        SPARSE_FIRST_USE.load(Ordering::Relaxed),
        SPARSE_ENSURED.load(Ordering::Relaxed)
    );
    crate::log::flush();
    unsafe { crate::eh::end_process_now(COMMIT_FAILED_STATUS) };
    std::process::abort()
}

/// Commit a single `PAGE`-aligned lazy page while `LAZY.write()` is held.
///
/// Returns `Ok(None)` if `page` is not marked, `Ok(Some(was_sparse))` after committing and
/// unmarking it, or `Err((was_sparse, win32_err))` with its mark kept intact.
unsafe fn try_commit_page_locked(g: &mut Sets, page: usize) -> Result<Option<bool>, (bool, u32)> {
    let in_sparse = g.sparse.contains(&page);
    let in_sparse_phys = g.sparse_phys.contains(&page);
    let in_phys = g.phys.contains(&page);
    if !in_sparse && !in_sparse_phys && !in_phys {
        return Ok(None);
    }
    let sparse = in_sparse || in_sparse_phys;
    match commit_run_marking(page, PAGE, |_| {}) {
        Ok(()) => {
            if in_sparse {
                g.sparse.remove(&page);
            }
            if in_sparse_phys {
                g.sparse_phys.remove(&page);
            }
            if in_phys {
                g.phys.remove(&page);
            }
            Ok(Some(sparse))
        }
        Err((_, err)) => Err((sparse, err)),
    }
}

/// Final commit pass under ONE `LAZY.write()` hold once view reclamation has given up, shared by
/// `lazy::commit`, `lazy::ensure_in`, and `lazy::try_commit_or_ballast`:
/// 1. Run `attempt(g, false)` under `LAZY.write()`. If it succeeds, return `Ok((v, false))`.
/// 2. On failure, still under the same `LAZY.write()` hold, call `alloc_guard::release_ballast()`
///    (lock-free, allocation-free; waits for any in-flight `VirtualFree` of the ballast) and run
///    `attempt(g, true)` **again whatever `release_ballast()` returned** so a thread losing the
///    ballast race still observes freshly freed memory or already-committed pages.
/// 3. Drop `LAZY.write()` before returning `Err(e)` so callers invoke `commit_failed` unlocked.
///
/// Lock order: `AWAY -> REGIONS -> STATE -> LAZY`; this hold never waits for `STATE`, `AWAY`, or
/// `REGIONS`.
unsafe fn commit_with_ballast_under_lazy<T, E>(
    mut attempt: impl FnMut(&mut Sets, bool) -> Result<T, E>,
) -> Result<(T, bool), E> {
    let mut g = write();
    match attempt(&mut g, false) {
        Ok(v) => {
            drop(g);
            Ok((v, false))
        }
        Err(_) => {
            let freed = crate::alloc_guard::release_ballast();
            let res = attempt(&mut g, freed);
            drop(g);
            match res {
                Ok(v) => Ok((v, freed)),
                Err(e) => Err(e),
            }
        }
    }
}

/// Commit `page` if it is a lazy one (`true`: it was marked and is now committed).
///
/// Releases `LAZY` during view reclamation (keeping the page marked so concurrent threads touching
/// it wait or recover instead of crashing). Once reclaim gives up, performs one final atomic
/// `LAZY.write()` pass with ballast release and unconditional retry before calling `commit_failed`.
unsafe fn commit(page: usize) -> bool {
    let mut deadline: Option<Instant> = None;

    loop {
        let res = {
            let mut g = write();
            try_commit_page_locked(&mut g, page)
        };
        match res {
            Ok(None) => return false,
            Ok(Some(sparse)) => {
                if sparse {
                    SPARSE_FIRST_USE.fetch_add(1, Ordering::Relaxed);
                }
                return true;
            }
            Err(_) => {
                let dl = *deadline.get_or_insert_with(|| Instant::now() + reclaim_fatal_limit());
                let rem = dl.saturating_duration_since(Instant::now());
                if !rem.is_zero() && reclaim_views_for_commit(rem) {
                    continue;
                }
                break;
            }
        }
    }

    match commit_with_ballast_under_lazy(|g, _| unsafe { try_commit_page_locked(g, page) }) {
        Ok((None, _)) => false,
        Ok((Some(sparse), freed)) => {
            if freed {
                crate::alloc_guard::note_recovered(PAGE);
            }
            if sparse {
                SPARSE_FIRST_USE.fetch_add(1, Ordering::Relaxed);
            }
            true
        }
        Err((sparse, err)) => {
            commit_failed(page, PAGE, err, if sparse { "first use" } else { "first use of a physical page" });
        }
    }
}

/// Commit the 64 KiB lazy page holding `addr` if it is marked in any lazy set (`phys`, `sparse`,
/// or `sparse_phys`), for UCL's own first touches with `STATE` held (`sparse::copy_back`,
/// `sparse::store_imm`).
///
/// Returns `Ok(true)` when this call committed and unmarked the page, `Ok(false)` when it was not
/// marked, or `Err(win32_err)` on failure after releasing `LAZY` with the lazy mark kept intact so
/// the caller can recover under `STATE` and retry.
pub(crate) unsafe fn try_commit(addr: usize) -> Result<bool, u32> {
    let page = addr & !(PAGE - 1);
    {
        let g = read();
        let marked = g.phys.contains(&page) || (SPARSE_USED.load(Ordering::Acquire) && is_sparse_page(&g, page));
        if !marked {
            return Ok(false);
        }
    }
    let res = {
        let mut g = write();
        try_commit_page_locked(&mut g, page)
    };
    match res {
        Ok(None) => Ok(false),
        Ok(Some(sparse)) => {
            if sparse {
                SPARSE_ENSURED.fetch_add(1, Ordering::Relaxed);
            }
            Ok(true)
        }
        Err((_, err)) => Err(err),
    }
}

/// Final `LAZY.write()` pass with ballast release and unconditional retry for `try_commit` callers
/// (`State::ensure_lazy_for_write`) once in-place view reclamation has given up.
pub(crate) unsafe fn try_commit_or_ballast(addr: usize) -> Result<bool, u32> {
    let page = addr & !(PAGE - 1);
    match commit_with_ballast_under_lazy(|g, _| unsafe { try_commit_page_locked(g, page) }) {
        Ok((None, _)) => Ok(false),
        Ok((Some(sparse), freed)) => {
            if freed {
                crate::alloc_guard::note_recovered(PAGE);
            }
            if sparse {
                SPARSE_ENSURED.fetch_add(1, Ordering::Relaxed);
            }
            Ok(true)
        }
        Err((_, err)) => Err(err),
    }
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    let r = &*(*info).ExceptionRecord;
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let page = r.ExceptionInformation[1] & !(PAGE - 1);
    // (`mapped`: a physical page mapped away; the sparse windows' other lazy pages are many more
    // and are not noted: the page log would lose the history of the mapped ones sooner)
    let (lazy, mapped) = {
        let g = read();
        let mapped = g.phys.contains(&page) || g.sparse_phys.contains(&page);
        (mapped || g.sparse.contains(&page), mapped)
    };
    if lazy && commit(page) {
        // (at a crash this tells a page the title never wrote here from one written and wiped; the
        // exact address. A write may be UCL's own, landing GPU data: `sparse::copy_back`)
        let what = if r.ExceptionInformation[0] == 1 { "first touch by a write (committed zeros)" } else { "first touch by a read (committed zeros)" };
        if mapped {
            super::page_log::note_from_handler(what, r.ExceptionInformation[1], 0, 0);
        }
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if r.ExceptionInformation[0] == 1 && super::window_use::idle::stored(r.ExceptionInformation[1]) {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if allows(r.ExceptionInformation[0], r.ExceptionInformation[1]) {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    // A page the title maps at several addresses, used at one its copy left. Only for the title's
    // own code: UCL's may fault with a lock held that the mapping needs.
    let closed = r.ExceptionInformation[0] == 1 && allows(0, r.ExceptionInformation[1]);
    let title = r.ExceptionInformation[0] <= 1 && of_title(r.ExceptionAddress as usize, (*info).ContextRecord);
    if title
        // (or another thread just did)
        && (super::bring_back(r.ExceptionInformation[1], 1) || allows(r.ExceptionInformation[0], r.ExceptionInformation[1]))
    {
        if closed {
            note_store_kept(r.ExceptionInformation[1]);
        }
        EXCEPTION_CONTINUE_EXECUTION
    } else if closed && !title && super::page_map::reopen(r.ExceptionInformation[1])
        // (or another thread just did)
        || !title
            && (super::coming_back::open_for_own(r.ExceptionInformation[1]) || allows(r.ExceptionInformation[0], r.ExceptionInformation[1]))
    {
        EXCEPTION_CONTINUE_EXECUTION
    } else {
        EXCEPTION_CONTINUE_SEARCH
    }
}

/// Whether the title's code runs at `ip`, or a system library it called (its `memcpy`): the first
/// return address on the stack that is the title's or UCL's says for whom.
unsafe fn of_title(ip: usize, context: *const windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) -> bool {
    let guest = |a: usize| crate::modules::image_base_for_addr(a).is_some();
    let own = own_image();
    if guest(ip) {
        return true;
    }
    if own.contains(&ip) || context.is_null() {
        return false;
    }
    const WORDS: usize = 256;
    let sp = (*context).Rsp as usize & !7;
    // (the thread's stack ends somewhere above)
    let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
    if VirtualQuery(sp as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0 || m.State != MEM_COMMIT {
        return false;
    }
    let end = (m.BaseAddress as usize + m.RegionSize).min(sp + WORDS * 8);
    caller((sp..end).step_by(8).map(|p| *(p as *const usize)), &guest, &|a| own.contains(&a)) == Some(true)
}

/// The first of the words that is an address of the title's (true) or UCL's (false).
fn caller(words: impl IntoIterator<Item = usize>, title: &dyn Fn(usize) -> bool, own: &dyn Fn(usize) -> bool) -> Option<bool> {
    words.into_iter().find_map(|w| if own(w) { Some(false) } else { title(w).then_some(true) })
}

/// The addresses of UCL's own program.
fn own_image() -> std::ops::Range<usize> {
    static IMAGE: OnceLock<std::ops::Range<usize>> = OnceLock::new();
    IMAGE
        .get_or_init(|| unsafe {
            let base = windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) as usize;
            // SizeOfImage of the PE32+ header
            let header = base + *((base + 0x3C) as *const u32) as usize;
            base..base + *((header + 0x50) as *const u32) as usize
        })
        .clone()
}

#[test]
fn a_fault_in_a_library_is_of_whoever_called_it() {
    let (title, own) = (|a: usize| (100..200).contains(&a), |a: usize| (300..400).contains(&a));
    assert_eq!(caller([1, 2, 150, 350], &title, &own), Some(true));
    assert_eq!(caller([1, 350, 150], &title, &own), Some(false));
    assert_eq!(caller([1, 2], &title, &own), None);
    let here = own_image();
    assert!(here.contains(&(own_image as fn() -> _ as usize)) && !here.contains(&(unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(windows_sys::w!("ntdll.dll")) } as usize)));
    assert!(unsafe { !of_title(own_image as fn() -> _ as usize, std::ptr::null()) });
}

/// A store of the title's to a page that was leaving this address (`page_map::close_old`): it
/// waited for the move, and was lost before.
fn note_store_kept(at: usize) {
    static KEPT: AtomicU64 = AtomicU64::new(0);
    let n = KEPT.fetch_add(1, Ordering::Relaxed) + 1;
    super::page_log::note_from_handler("store while its page was leaving this address (kept)", at, 0, 0);
    if n.is_power_of_two() {
        crate::xlog_info!("kernelx: a store came while its page was leaving that address ({at:#x}), and was kept; {n} so far");
    }
}

unsafe fn allows(access: usize, at: usize) -> bool {
    let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
    if VirtualQuery(at as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0 || m.State != MEM_COMMIT || m.Protect & PAGE_GUARD != 0 {
        return false;
    }
    let writes = PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    let reads = writes | PAGE_READONLY | PAGE_EXECUTE_READ;
    match access {
        0 => m.Protect & reads != 0,
        1 => m.Protect & writes != 0,
        _ => false,
    }
}

/// `page` (reserved, 64 KiB aligned) is mapped: committed on first use.
pub fn mark(page: usize) {
    install();
    let mut g = write();
    if SPARSE_USED.load(Ordering::Acquire) {
        g.sparse.remove(&page);
        g.sparse_phys.remove(&page);
    }
    g.phys.insert(page);
}

/// `page` (reserved, 64 KiB aligned, inside a sparse window) is mapped away via `AWAY.at`:
/// committed on first use and visible to both `AWAY` (`unmark`/`is_marked`) and sparse gates
/// (`sparse_is_marked`/`sparse_all`/`ensure_sparse`).
pub(super) fn mark_sparse_phys(page: usize) {
    debug_assert!(page % PAGE == 0);
    install();
    let mut g = write();
    g.phys.remove(&page);
    g.sparse.remove(&page);
    g.sparse_phys.insert(page);
    SPARSE_USED.store(true, Ordering::Release);
}

/// `page` is unmapped from `AWAY.at`: true if it was never used (nothing to keep of it).
pub(super) fn unmark(page: usize) -> bool {
    let mut g = write();
    g.phys.remove(&page) || (SPARSE_USED.load(Ordering::Acquire) && g.sparse_phys.remove(&page))
}

/// Whether `page` is mapped in `AWAY.at` and still not committed.
pub(super) fn is_marked(page: usize) -> bool {
    let g = read();
    g.phys.contains(&page) || (SPARSE_USED.load(Ordering::Acquire) && g.sparse_phys.contains(&page))
}

/// Whether any 64 KiB page overlapping `[p, p + len)` is an `AWAY`-owned lazy page (`phys` or `sparse_phys`).
pub(super) fn phys_any(p: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let (first, end) = pages_of(p, len);
    let g = read();
    g.phys.range(first..end).next().is_some()
        || (SPARSE_USED.load(Ordering::Acquire) && g.sparse_phys.range(first..end).next().is_some())
}

/// A physical page mapped at `page` left `AWAY.at` while staying uncommitted in a sparse window
/// (freed by `FreeTitlePhysicalPages` or unmapped at its own sparse home): move any `sparse_phys`
/// mark to `sparse` so the address still reads as zeros, faults in on first touch, and cleans up
/// on decommit/release. Returns true if a `sparse_phys` mark was moved.
pub(super) fn detach_sparse_phys(page: usize) -> bool {
    if !SPARSE_USED.load(Ordering::Acquire) {
        return false;
    }
    let mut g = write();
    if g.sparse_phys.remove(&page) {
        g.sparse.insert(page);
        true
    } else {
        false
    }
}

/// Number of 64 KiB plain physical pages currently mapped lazily (still uncommitted).
pub(super) fn count() -> usize {
    read().phys.len()
}

/// The 64 KiB pages of `[start, start + len)` (whole pages, both 64 KiB aligned; reserved) are
/// sparse-window memory committed on first use (not owned by `AWAY`).
pub(crate) fn mark_sparse(start: usize, len: usize) {
    debug_assert!(start % PAGE == 0 && len % PAGE == 0);
    if len == 0 {
        return;
    }
    install();
    let mut g = write();
    let mut page = start;
    while page < start + len {
        if !g.sparse_phys.contains(&page) && !g.phys.contains(&page) {
            g.sparse.insert(page);
        }
        page += PAGE;
    }
    SPARSE_USED.store(true, Ordering::Release);
}

/// The non-`AWAY` sparse pages lying wholly inside `[start, start + len)` go (decommitted or
/// released by their owner). `sparse_phys` pages owned by `AWAY` are left intact; a page only
/// partly inside keeps its mark.
pub(crate) fn unmark_sparse(start: usize, len: usize) {
    if len == 0 || !SPARSE_USED.load(Ordering::Acquire) {
        return;
    }
    remove_wholly_inside(&mut write().sparse, start, len);
}

/// Clear ALL lazy sparse marks (`sparse` and `sparse_phys`) overlapping `[start, start + len)` on
/// `MEM_RELEASE` of an entire reservation so reused VA never inherits stale marks.
pub(crate) fn unmark_sparse_all(start: usize, len: usize) {
    if len == 0 || !SPARSE_USED.load(Ordering::Acquire) {
        return;
    }
    let (first, end) = pages_of(start, len);
    let mut g = write();
    let gone_s: Vec<usize> = g.sparse.range(first..end).copied().collect();
    for page in gone_s {
        g.sparse.remove(&page);
    }
    let gone_p: Vec<usize> = g.sparse_phys.range(first..end).copied().collect();
    for page in gone_p {
        g.sparse_phys.remove(&page);
    }
}

/// `unmark_sparse`, if every page overlapping `[start, start + len)` is a non-`AWAY` lazy sparse
/// page (true): nothing of the range is committed then, so there is nothing for the OS to decommit.
/// Asked and done under one lock: a page committed meanwhile by its first use (or an `AWAY` page)
/// makes it false.
pub(crate) fn unmark_sparse_if_all(start: usize, len: usize) -> bool {
    if len == 0 || !SPARSE_USED.load(Ordering::Acquire) {
        return false;
    }
    let (first, end) = pages_of(start, len);
    let mut g = write();
    if g.sparse.range(first..end).count() != (end - first) / PAGE {
        return false;
    }
    remove_wholly_inside(&mut g.sparse, start, len);
    true
}

fn remove_wholly_inside(set: &mut BTreeSet<usize>, start: usize, len: usize) {
    let first = start.next_multiple_of(PAGE);
    let end = start.saturating_add(len) & !(PAGE - 1);
    if first >= end {
        return;
    }
    let gone: Vec<usize> = set.range(first..end).copied().collect();
    for page in gone {
        set.remove(&page);
    }
}

/// The 64 KiB pages overlapping `[p, p + len)` (first, end).
fn pages_of(p: usize, len: usize) -> (usize, usize) {
    (p & !(PAGE - 1), p.saturating_add(len).saturating_add(PAGE - 1) & !(PAGE - 1))
}

fn is_sparse_page(g: &Sets, page: usize) -> bool {
    g.sparse.contains(&page) || g.sparse_phys.contains(&page)
}

/// Whether any page overlapping `[p, p + len)` is a lazy sparse page (`sparse` or `sparse_phys`).
pub(crate) fn sparse_any(p: usize, len: usize) -> bool {
    if len == 0 || !SPARSE_USED.load(Ordering::Acquire) {
        return false;
    }
    let (first, end) = pages_of(p, len);
    let g = read();
    g.sparse.range(first..end).next().is_some() || g.sparse_phys.range(first..end).next().is_some()
}

/// Whether every page overlapping `[p, p + len)` is a lazy sparse page (all zeros, uncommitted).
pub(crate) fn sparse_all(p: usize, len: usize) -> bool {
    if len == 0 || !SPARSE_USED.load(Ordering::Acquire) {
        return false;
    }
    let (first, end) = pages_of(p, len);
    let g = read();
    g.sparse.range(first..end).count() + g.sparse_phys.range(first..end).count() == (end - first) / PAGE
}

/// Whether the 64 KiB page holding `p` is a lazy page of any kind and so not committed yet (its
/// mark goes only after its commit succeeds): it reads as zeros, and a read of it from outside the
/// title's own code (`ReadProcessMemory`, a kernel call) faults where the lazy handler never sees
/// it.
pub(crate) fn uncommitted(p: usize) -> bool {
    let page = p & !(PAGE - 1);
    let g = read();
    g.phys.contains(&page) || (SPARSE_USED.load(Ordering::Acquire) && is_sparse_page(&g, page))
}

/// Which lazy set marks the 64 KiB page holding `p` ("phys", "sparse", "sparse_phys" or "none").
pub(crate) fn mark_kind(p: usize) -> &'static str {
    let page = p & !(PAGE - 1);
    let g = read();
    mark_kind_locked(&g, page)
}

fn mark_kind_locked(g: &Sets, page: usize) -> &'static str {
    if g.phys.contains(&page) {
        "phys"
    } else if g.sparse_phys.contains(&page) {
        "sparse_phys"
    } else if g.sparse.contains(&page) {
        "sparse"
    } else {
        "none"
    }
}

/// Lock-free check whether any 64 KiB sparse page is currently marked lazy (`sparse` or
/// `sparse_phys`).
#[inline]
pub(crate) fn any_sparse_marked() -> bool {
    SPARSE_MARKED_COUNT.load(Ordering::Acquire) != 0
}

/// Shared read guard over `LAZY` for batch per-tile checks on the sparse submit hot path.
/// Callers must drop this before reading title memory (a lazy page fault acquires `LAZY.write()`).
pub(crate) struct SparseMarks(std::sync::RwLockReadGuard<'static, Sets>);

impl SparseMarks {
    #[inline]
    pub(crate) fn is_marked(&self, p: usize) -> bool {
        is_sparse_page(&self.0, p & !(PAGE - 1))
    }
}

/// Acquire a single `LAZY.read()` guard only when at least one lazy sparse page is currently
/// marked; returns `None` lock-free when none are marked.
#[inline]
pub(crate) fn sparse_marks_if_any() -> Option<SparseMarks> {
    if !any_sparse_marked() {
        return None;
    }
    let g = read();
    if g.sparse.is_empty() && g.sparse_phys.is_empty() {
        return None;
    }
    Some(SparseMarks(g))
}

/// Whether the 64 KiB page holding `p` is a lazy sparse page (`sparse` or `sparse_phys`).
pub(crate) fn sparse_is_marked(p: usize) -> bool {
    any_sparse_marked() && is_sparse_page(&read(), p & !(PAGE - 1))
}

/// The end of the run of lazy sparse pages from the one holding `p` (marked itself), at most
/// `limit`.
pub(crate) fn sparse_run_end(p: usize, limit: usize) -> usize {
    let g = read();
    let mut end = (p & !(PAGE - 1)) + PAGE;
    while end < limit && is_sparse_page(&g, end) {
        end += PAGE;
    }
    end.min(limit)
}

/// Lazy sparse pages still reserved: `(alloc_or_commit_or_home, phys_mapped_in_sparse)`.
pub(crate) fn sparse_counts() -> (usize, usize) {
    if !SPARSE_USED.load(Ordering::Acquire) {
        return (0, 0);
    }
    let g = read();
    (g.sparse.len(), g.sparse_phys.len())
}

/// Lazy sparse pages committed so far: (by first use, by `ensure`).
pub(crate) fn sparse_committed() -> (u64, u64) {
    (SPARSE_FIRST_USE.load(Ordering::Relaxed), SPARSE_ENSURED.load(Ordering::Relaxed))
}

/// The first lazy sparse page in `[start, end)` (its address, at least `start`), if any.
pub(crate) fn sparse_first_in(start: usize, end: usize) -> Option<usize> {
    if start >= end || !SPARSE_USED.load(Ordering::Acquire) {
        return None;
    }
    let first = start & !(PAGE - 1);
    let g = read();
    // (one after `start`: the page holding it, marked since the caller asked, is not one that starts
    // later)
    let a = g.sparse.range(first..end).copied().find(|&p| p > start);
    let b = g.sparse_phys.range(first..end).copied().find(|&p| p > start);
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, y) => x.or(y),
    }
}

/// Total bytes of non-`AWAY` lazy sparse pages (`LAZY.sparse`) overlapping `ranges` (`(base, len)`).
/// Callers pass sorted, non-overlapping ranges that already exclude `PHYS_BLOCKS` homes and `AWAY`
/// mappings; `LAZY.sparse_phys` is omitted because mapped physical pages are billed via `PHYS_BLOCKS`.
pub(crate) fn sparse_bytes_in_ranges(ranges: &[(usize, usize)]) -> u64 {
    if ranges.is_empty() || !SPARSE_USED.load(Ordering::Acquire) {
        return 0;
    }
    let g = read();
    let mut total = 0u64;
    for &(base, len) in ranges {
        if base == 0 || len == 0 {
            continue;
        }
        let end = base.saturating_add(len);
        let first = base & !(PAGE - 1);
        for &page in g.sparse.range(first..end) {
            let s = page.max(base);
            let e = page.saturating_add(PAGE).min(end);
            if e > s {
                total = total.saturating_add((e - s) as u64);
            }
        }
    }
    total
}

/// Coalesce sorted `PAGE`-aligned addresses into contiguous `(start, byte_len)` runs.
pub(super) fn coalesce_page_runs(pages: &[usize]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0;
    while i < pages.len() {
        let start = pages[i];
        let mut end = start.saturating_add(PAGE);
        i += 1;
        while i < pages.len() && pages[i] == end {
            end = end.saturating_add(PAGE);
            i += 1;
        }
        runs.push((start, end - start));
    }
    runs
}

/// CPU-copy commit for callers outside `LAZY` (`resolve_physical_pages`): try, run view
/// reclamation while time remains (`reclaim_error_limit()`, optionally bounded by an outer
/// `AWAY` call budget `(budget, spent, rounds)`), try once more unconditionally, then spend UCL's
/// ballast (waiting for any in-flight ballast release and retrying if the ballast was released)
/// before failing.
pub(crate) unsafe fn commit_or_reclaim_then_ballast_budgeted(
    start: usize,
    len: usize,
    mut call_budget: Option<(Duration, &mut Duration, &mut u64)>,
) -> Option<usize> {
    let mut failed = commit_run(start, len)?;
    let mut loop_lim = ErrorReclaimLoop::start(reclaim_error_limit());
    while let Some((page_rem, wall_rem)) = loop_lim.remaining() {
        let round_cap = match call_budget.as_ref() {
            Some((budget, spent, _)) => match budget.checked_sub(**spent).filter(|d| !d.is_zero()) {
                Some(rem) => rem,
                None => break,
            },
            None => wall_rem,
        };
        let t0 = Instant::now();
        let (helped, state_wait) = reclaim_views_for_commit_timed(page_rem.min(round_cap), wall_rem.min(round_cap));
        if let Some((_, ref mut spent, ref mut rounds)) = call_budget {
            **spent = spent.saturating_add(t0.elapsed());
            **rounds += 1;
        }
        loop_lim.credit_state_wait(state_wait);
        if !helped {
            break;
        }
        match commit_run(start, len) {
            None => return None,
            Some(p) => failed = p,
        }
    }
    if commit_run(start, len).is_none() {
        return None;
    }
    let freed_now = crate::alloc_guard::release_ballast();
    if !freed_now && !crate::alloc_guard::ballast_was_released() {
        return Some(failed);
    }
    let failed = commit_run(start, len);
    if failed.is_none() && freed_now {
        crate::alloc_guard::note_recovered(len);
    }
    failed
}

#[cfg(test)]
pub(crate) unsafe fn commit_or_reclaim_then_ballast(start: usize, len: usize) -> Option<usize> {
    commit_or_reclaim_then_ballast_budgeted(start, len, None)
}

/// Attempt to commit `[start, start + len)` after releasing UCL's ballast (waiting for any
/// in-flight ballast release and retrying if the ballast was already released). Returns `Ok(())`
/// on success (recording recovery only when this call freed the ballast), or `Err((page, err))`
/// for the caller's fallback or `commit_failed`.
pub(super) unsafe fn try_commit_with_ballast(start: usize, len: usize) -> Result<(), (usize, u32)> {
    let prev_err = GetLastError();
    let freed_now = crate::alloc_guard::release_ballast();
    if freed_now || crate::alloc_guard::ballast_was_released() {
        match commit_run_marking(start, len, |_| {}) {
            Ok(()) => {
                if freed_now {
                    crate::alloc_guard::note_recovered(len);
                }
                return Ok(());
            }
            Err(e) => return Err(e),
        }
    }
    Err((start, prev_err))
}

#[cfg(test)]
thread_local! {
    /// Tests: the commits `commit_run` fails next on this thread, as without memory.
    pub(crate) static FAIL_COMMITS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Tests: condition-based commit failure hook on this thread. Returns `true` to fail the
    /// commit `(start, len)` until the test's recovery condition holds, regardless of retry count.
    static COMMIT_FAIL_HOOK: std::cell::RefCell<Option<Box<dyn FnMut(usize, usize) -> bool>>> =
        const { std::cell::RefCell::new(None) };
    /// Tests: per-thread recovery hook used by `reclaim_views_for_commit` (for Stage B tests with
    /// an isolated `State` and fake maker).
    static RECLAIM_VIEWS_HOOK: std::cell::RefCell<Option<Box<dyn FnMut() -> bool>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) struct CommitFailHookGuard;

#[cfg(test)]
impl Drop for CommitFailHookGuard {
    fn drop(&mut self) {
        COMMIT_FAIL_HOOK.with(|h| *h.borrow_mut() = None);
    }
}

#[cfg(test)]
pub(crate) fn set_commit_fail_hook(pred: impl FnMut(usize, usize) -> bool + 'static) -> CommitFailHookGuard {
    COMMIT_FAIL_HOOK.with(|h| *h.borrow_mut() = Some(Box::new(pred)));
    CommitFailHookGuard
}

#[cfg(test)]
pub(crate) struct ReclaimViewsHookGuard;

#[cfg(test)]
impl Drop for ReclaimViewsHookGuard {
    fn drop(&mut self) {
        RECLAIM_VIEWS_HOOK.with(|h| *h.borrow_mut() = None);
    }
}

#[cfg(test)]
pub(crate) fn set_reclaim_views_hook(recover: impl FnMut() -> bool + 'static) -> ReclaimViewsHookGuard {
    RECLAIM_VIEWS_HOOK.with(|h| *h.borrow_mut() = Some(Box::new(recover)));
    ReclaimViewsHookGuard
}

#[cfg(test)]
fn test_fail_commit(start: usize, len: usize) -> bool {
    if FAIL_COMMITS.get() > 0 {
        FAIL_COMMITS.set(FAIL_COMMITS.get() - 1);
        return true;
    }
    COMMIT_FAIL_HOOK.with(|h| h.borrow_mut().as_mut().is_some_and(|pred| pred(start, len)))
}

/// Low-level CPU-copy commit primitive (single `VirtualAlloc(..., MEM_COMMIT, protect)` attempt,
/// honoring test failure hooks).
pub(super) unsafe fn try_commit_raw_ex(addr: *const c_void, len: usize, alloc_type: u32, protect: u32) -> *mut c_void {
    #[cfg(test)]
    if alloc_type & MEM_COMMIT != 0 && test_fail_commit(addr as usize, len) {
        windows_sys::Win32::Foundation::SetLastError(ERROR_NOT_ENOUGH_MEMORY);
        return std::ptr::null_mut();
    }
    VirtualAlloc(addr, len, alloc_type, protect)
}

pub(super) unsafe fn try_commit_raw(start: usize, len: usize) -> bool {
    let protection = super::coming_back::commit_protection(start, len);
    let ok = !try_commit_raw_ex(start as *const c_void, len, MEM_COMMIT, protection).is_null();
    if !ok {
        super::coming_back::commit_failed(protection);
    }
    ok
}

/// Reclaim retired GPU page views during CPU-commit recovery (delegates to
/// `sparse::reclaim_views_timed`, or a per-thread test hook when installed), returning
/// `(helped, state_wait)`.
///
/// Must NEVER be called with `LAZY` held. Returns `(false, Duration::ZERO)` immediately when the
/// calling thread already owns `sparse::STATE` so it never waits for `STATE` against itself.
pub(super) fn reclaim_views_for_commit_timed(limit: Duration, max_wall: Duration) -> (bool, Duration) {
    if crate::hle::d3d12x::sparse::state_held_by_current_thread() {
        return (false, Duration::ZERO);
    }
    #[cfg(test)]
    if let Some(recovered) = RECLAIM_VIEWS_HOOK.with(|h| h.borrow_mut().as_mut().map(|f| f())) {
        return (recovered, Duration::ZERO);
    }
    crate::hle::d3d12x::sparse::reclaim_views_timed(limit, max_wall)
}

/// Reclaim retired GPU page views during CPU-commit recovery (delegates to
/// `reclaim_views_for_commit_timed` with the default hard cap so all fatal and error commit sites
/// share a single path into `sparse::reclaim_views_timed`).
pub(super) fn reclaim_views_for_commit(limit: Duration) -> bool {
    reclaim_views_for_commit_timed(limit, crate::hle::d3d12x::sparse::default_reclaim_hard_cap(limit)).0
}

/// Commit a contiguous run `[start, start + len)` of `PAGE`-aligned lazy pages in one
/// `VirtualAlloc(MEM_COMMIT)` call so the host kernel maps a single VM/dmem run instead of one per
/// 64 KiB page. Falls back page-by-page if the run crosses a reservation boundary.
///
/// Calls `on_committed(page)` immediately after each `PAGE` is committed (including in the
/// page-by-page fallback) so callers remove a lazy mark only after its own commit succeeded.
/// Returns `Err((failed_page, win32_err))` on the first page that could not be committed.
unsafe fn commit_run_marking(start: usize, len: usize, mut on_committed: impl FnMut(usize)) -> Result<(), (usize, u32)> {
    #[cfg(test)]
    if test_fail_commit(start, len) {
        return Err((start, ERROR_NOT_ENOUGH_MEMORY));
    }
    if !VirtualAlloc(start as *const c_void, len, MEM_COMMIT, PAGE_READWRITE).is_null() {
        let mut page = start;
        while page < start + len {
            on_committed(page);
            page += PAGE;
        }
        return Ok(());
    }
    let run_err = GetLastError();
    if len <= PAGE {
        return Err((start, run_err));
    }
    let mut failed: Option<(usize, u32)> = None;
    let mut page = start;
    while page < start + len {
        #[cfg(test)]
        if test_fail_commit(page, PAGE) {
            if failed.is_none() {
                failed = Some((page, ERROR_NOT_ENOUGH_MEMORY));
            }
            page += PAGE;
            continue;
        }
        if !VirtualAlloc(page as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null() {
            on_committed(page);
        } else if failed.is_none() {
            failed = Some((page, GetLastError()));
        }
        page += PAGE;
    }
    match failed {
        None => Ok(()),
        Some(err) => Err(err),
    }
}

/// Commit a contiguous run `[start, start + len)` of lazy pages, returning the first page that
/// could not be committed.
unsafe fn commit_run(start: usize, len: usize) -> Option<usize> {
    commit_run_marking(start, len, |_| {}).err().map(|(page, _)| page)
}

// A coalescing milestone sums unrelated calls. Record each large successful
// request separately after all LAZY locks and retries, without recording VAs.
const LARGE_PAGES: u64 = (8 << 20) / PAGE as u64;
const LARGE_LOG_LIMIT: u64 = 64;

fn take_large_sample(counter: &AtomicU64, pages: u64, enabled: impl FnOnce() -> bool) -> bool {
    pages >= LARGE_PAGES
        && enabled()
        && counter.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
            (v < LARGE_LOG_LIMIT).then(|| v + 1)
        }).is_ok()
}

#[cold]
#[track_caller]
fn note_large_commit(len: usize, phys_too: bool, pages: u64, sparse: u64, runs: u64) {
    static EMITTED: AtomicU64 = AtomicU64::new(0);
    if !take_large_sample(&EMITTED, pages, crate::ram_telemetry::enabled) {
        return;
    }
    let caller = std::panic::Location::caller();
    let file = caller.file().rsplit(['/', '\\']).next().unwrap_or("?");
    let line = caller.line();
    let op = if phys_too { "ensure" } else { "ensure_sparse" };
    let committed = pages * PAGE as u64;
    let phys = pages - sparse;
    crate::xlog_info!(
        "kernelx::lazy: large_commit caller={file}:{line} op={op} requested_bytes={len} committed_bytes={committed} sparse_pages={sparse} phys_pages={phys} runs={runs}"
    );
}

/// The lazy pages of `[p, p + len)` committed – memory a kernel call or UCL writes.
/// Contiguous lazy pages are committed in one `VirtualAlloc(MEM_COMMIT)` per run rather than
/// one per 64 KiB page to avoid fragmenting host VM/direct-memory map entries during streaming.
/// A page that cannot be committed ends the process (see the module's notes).
#[track_caller]
pub fn ensure(p: usize, len: usize) {
    crate::hle::d3d11x::tex_watch::before_syscall_write(p, len);
    super::window_use::needed(p, len);
    ensure_in(p, len, true);
}

/// Commits lazy pages for a read-only kernel caller (e.g. `WriteFile`) without unwatching.
#[track_caller]
pub fn ensure_read(p: usize, len: usize) {
    super::window_use::needed(p, len);
    ensure_in(p, len, true);
}

/// `ensure` for the sparse pages only: for the writes and the title's commits and protections
/// that only memory of `alloc_lazy` has to be committed for (the physical pages are left as they
/// always were there).
#[track_caller]
pub(crate) fn ensure_sparse(p: usize, len: usize) {
    super::window_use::needed(p, len);
    if SPARSE_USED.load(Ordering::Acquire) {
        ensure_in(p, len, false);
    }
}

/// Commit every lazy page still marked in `[start, end)` under an already-held `LAZY.write()`,
/// unmarking each page only after its own `VirtualAlloc(MEM_COMMIT)` succeeds.
unsafe fn commit_range_locked(
    g: &mut Sets,
    start: usize,
    end: usize,
    phys_too: bool,
    pages_count: &mut u64,
    sparse_count: &mut u64,
    runs_count: &mut u64,
    ballast_pages: &mut usize,
    count_for_ballast: bool,
) -> Result<(), commit_evidence::Failure> {
    let phys: Vec<usize> = if phys_too { g.phys.range(start..end).copied().collect() } else { Vec::new() };
    let sparse_only: Vec<usize> = g.sparse.range(start..end).copied().collect();
    let sparse_phys: Vec<usize> = g.sparse_phys.range(start..end).copied().collect();
    if phys.is_empty() && sparse_only.is_empty() && sparse_phys.is_empty() {
        return Ok(());
    }
    let mut sparse = sparse_only;
    if !sparse_phys.is_empty() {
        sparse.extend(sparse_phys);
        sparse.sort_unstable();
    }
    let (phys_runs, sparse_runs) = (coalesce_page_runs(&phys), coalesce_page_runs(&sparse));
    let mut err_out = None;
    let mut sparse_done = 0u64;

    // Under `LAZY`: each page's mark is removed only after its own commit succeeded so a
    // failure can drop `LAZY` for recovery without exposing unmarked reserved pages.
    for &(run_start, run_len) in &phys_runs {
        let mut run_committed = 0u64;
        let res = commit_run_marking(run_start, run_len, |page| {
            if g.phys.remove(&page) {
                run_committed += 1;
            }
        });
        if run_committed > 0 {
            *pages_count += run_committed;
            *runs_count += 1;
            if count_for_ballast {
                *ballast_pages += run_committed as usize;
            }
        }
        if let Err(e) = res {
            err_out = Some(commit_evidence::Failure::locked(g, e, run_len));
            break;
        }
    }
    if err_out.is_none() {
        for &(run_start, run_len) in &sparse_runs {
            let mut run_committed = 0u64;
            let res = commit_run_marking(run_start, run_len, |page| {
                let removed = g.sparse.remove(&page) | g.sparse_phys.remove(&page);
                if removed {
                    run_committed += 1;
                    sparse_done += 1;
                }
            });
            if run_committed > 0 {
                *pages_count += run_committed;
                *runs_count += 1;
                if count_for_ballast {
                    *ballast_pages += run_committed as usize;
                }
            }
            if let Err(e) = res {
                err_out = Some(commit_evidence::Failure::locked(g, e, run_len));
                break;
            }
        }
    }
    if sparse_done > 0 {
        *sparse_count += sparse_done;
        SPARSE_ENSURED.fetch_add(sparse_done, Ordering::Relaxed);
    }
    match err_out {
        None => Ok(()),
        Some(e) => Err(e),
    }
}

#[track_caller]
fn ensure_in(p: usize, len: usize, phys_too: bool) {
    if len == 0 {
        return;
    }
    let (start, end) = pages_of(p, len);
    {
        let g = read();
        if (!phys_too || g.phys.range(start..end).next().is_none())
            && g.sparse.range(start..end).next().is_none()
            && g.sparse_phys.range(start..end).next().is_none()
        {
            return;
        }
    }
    let mut pages_count = 0u64;
    let mut sparse_count = 0u64;
    let mut runs_count = 0u64;
    let mut ballast_pages = 0usize;
    let mut deadline: Option<Instant> = None;

    let mut need_last_pass = false;
    let mut first = None;
    loop {
        let res = {
            let mut g = write();
            unsafe {
                commit_range_locked(
                    &mut g,
                    start,
                    end,
                    phys_too,
                    &mut pages_count,
                    &mut sparse_count,
                    &mut runs_count,
                    &mut ballast_pages,
                    false,
                )
            }
        };
        match res {
            Ok(()) => break,
            Err(failure) => {
                if deadline.is_none() {
                    first = commit_evidence::capture(failure, start, len, phys_too, false);
                }
                let dl = *deadline.get_or_insert_with(|| Instant::now() + reclaim_fatal_limit());
                let rem = dl.saturating_duration_since(Instant::now());
                if !rem.is_zero() && reclaim_views_for_commit(rem) {
                    continue;
                }
                need_last_pass = true;
                break;
            }
        }
    }

    if need_last_pass {
        match unsafe {
            commit_with_ballast_under_lazy(|g, count_for_ballast| {
                commit_range_locked(
                    g,
                    start,
                    end,
                    phys_too,
                    &mut pages_count,
                    &mut sparse_count,
                    &mut runs_count,
                    &mut ballast_pages,
                    count_for_ballast,
                )
            })
        } {
            Ok(((), freed)) => {
                if freed && ballast_pages > 0 {
                    crate::alloc_guard::note_recovered(ballast_pages * PAGE);
                }
            }
            Err(failure) => {
                let fatal = commit_evidence::capture(failure, start, len, phys_too, true);
                commit_failed(failure.page, PAGE, failure.err, commit_evidence::Reason { first, fatal });
            }
        }
    }

    if pages_count >= LARGE_PAGES {
        note_large_commit(len, phys_too, pages_count, sparse_count, runs_count);
    }
    if pages_count > runs_count {
        static PAGES_TOTAL: AtomicU64 = AtomicU64::new(0);
        static RUNS_TOTAL: AtomicU64 = AtomicU64::new(0);
        static SAVED_NEXT: AtomicU64 = AtomicU64::new(1024);
        let p_tot = PAGES_TOTAL.fetch_add(pages_count, Ordering::Relaxed) + pages_count;
        let r_tot = RUNS_TOTAL.fetch_add(runs_count, Ordering::Relaxed) + runs_count;
        let saved = p_tot.saturating_sub(r_tot);
        let mut milestone = SAVED_NEXT.load(Ordering::Relaxed);
        while saved >= milestone {
            if SAVED_NEXT.compare_exchange(milestone, milestone.saturating_mul(2), Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                crate::xlog_info!(
                    "kernelx::lazy: coalesced {p_tot} lazy pages into {r_tot} VirtualAlloc runs (saved {saved} VM map entries)"
                );
                break;
            }
            milestone = SAVED_NEXT.load(Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests;

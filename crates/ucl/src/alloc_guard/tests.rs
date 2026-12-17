#![cfg(feature = "t-core-host")]
use super::*;
use std::cell::Cell;
use std::fmt::Write as _;

/// The system allocator, failing the next `fail` asks.
struct Flaky {
    fail: AtomicUsize,
}

unsafe impl GlobalAlloc for Flaky {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if self.fail.load(Ordering::Relaxed) > 0 {
            self.fail.fetch_sub(1, Ordering::Relaxed);
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if self.fail.load(Ordering::Relaxed) > 0 {
            self.fail.fetch_sub(1, Ordering::Relaxed);
            return std::ptr::null_mut();
        }
        unsafe { System.realloc(p, l, n) }
    }
}

/// A ballast that can be freed `left` times; what was reported.
#[derive(Default)]
struct Spy {
    left: Cell<u32>,
    releases: Cell<u32>,
    reports: Cell<Option<(usize, bool, bool)>>,
}

impl OnFailure for Spy {
    fn release(&self) -> bool {
        self.releases.set(self.releases.get() + 1);
        let left = self.left.get();
        self.left.set(left.saturating_sub(1));
        left > 0
    }
    fn failed(&self, l: Layout, retried: bool, ok: bool) {
        self.reports.set(Some((l.size(), retried, ok)));
    }
}

fn guard(fail: usize, ballasts: u32) -> UclAlloc<Flaky, Spy> {
    let hook = Spy::default();
    hook.left.set(ballasts);
    UclAlloc { inner: Flaky { fail: AtomicUsize::new(fail) }, hook }
}

#[test]
fn a_failed_allocation_frees_the_ballast_and_asks_again() {
    let g = guard(1, 1);
    let l = Layout::from_size_align(712_208, 16).unwrap();
    let p = unsafe { g.alloc(l) };
    assert!(!p.is_null(), "got it the second time");
    assert_eq!(g.hook.releases.get(), 1);
    assert_eq!(g.hook.reports.get(), Some((712_208, true, true)));
    unsafe { g.dealloc(p, l) };
}

#[test]
fn with_the_ballast_spent_a_failure_is_asked_once_more_and_reported() {
    let g = guard(2, 1);
    let l = Layout::from_size_align(4096, 8).unwrap();
    assert!(unsafe { g.alloc(l) }.is_null(), "the retry fails too");
    assert_eq!(g.hook.reports.get(), Some((4096, true, false)));

    let g = guard(2, 0);
    assert!(unsafe { g.alloc(l) }.is_null(), "both asks fail with no ballast");
    assert_eq!(g.hook.releases.get(), 1, "asked for ballast once");
    assert_eq!(g.inner.fail.load(Ordering::Relaxed), 0, "asked inner allocator a second time");
    assert_eq!(g.hook.reports.get(), Some((4096, false, false)));

    let g = guard(1, 0);
    let p = unsafe { g.alloc(l) };
    assert!(!p.is_null(), "second ask succeeds even after ballast was already spent");
    assert_eq!(g.hook.releases.get(), 1);
    assert_eq!(g.hook.reports.get(), Some((4096, false, true)));
    unsafe { g.dealloc(p, l) };
}

#[test]
fn a_failed_realloc_keeps_the_bytes_and_is_asked_again() {
    let g = guard(0, 1);
    let l = Layout::from_size_align(64, 8).unwrap();
    let p = unsafe { g.alloc(l) };
    unsafe { p.write_bytes(0xab, 64) };
    g.inner.fail.store(1, Ordering::Relaxed);
    let q = unsafe { g.realloc(p, l, 1 << 20) };
    assert!(!q.is_null());
    assert_eq!(g.hook.reports.get(), Some((1 << 20, true, true)), "reported at the size asked for");
    assert!(unsafe { std::slice::from_raw_parts(q, 64) }.iter().all(|&b| b == 0xab));
    unsafe { g.dealloc(q, Layout::from_size_align(1 << 20, 8).unwrap()) };
}

#[test]
fn success_never_touches_the_hook() {
    let g = guard(0, 1);
    let l = Layout::from_size_align(100, 8).unwrap();
    let p = unsafe { g.alloc_zeroed(l) };
    assert!(!p.is_null());
    assert_eq!((g.hook.releases.get(), g.hook.reports.get()), (0, None));
    unsafe { g.dealloc(p, l) };
}

#[test]
fn the_report_names_the_size_and_the_callers_by_module_and_offset() {
    let mut t = StackText::<512>::new();
    let frames = [0x1_4000_1234usize as *mut std::ffi::c_void, 0x7ff0_0000_0010usize as *mut _];
    let exe: Vec<u16> = "C:\\games\\x\\ucl.exe".encode_utf16().collect();
    report(&mut t, Layout::from_size_align(712_208, 16).unwrap(), true, 32 << 20, &frames, |addr, f| {
        if addr >> 32 == 1 {
            f(0x1_4000_0000, &exe);
            true
        } else {
            false
        }
    });
    assert_eq!(
        std::str::from_utf8(t.as_bytes()).unwrap(),
        "ucl: memory: allocating 712208 bytes (align 16) failed again after freeing the 32 MiB ballast; called from ucl.exe+0x1234 0x7ff000000010\n"
    );
}

#[test]
fn text_that_does_not_fit_is_cut_at_a_character() {
    let mut t = StackText::<4>::new();
    let _ = write!(t, "ab€cd");
    assert_eq!(t.as_bytes(), b"ab", "not half of the euro sign");
    let _ = write!(t, "e");
    assert_eq!(t.as_bytes(), b"abe");
}

#[test]
fn concurrent_release_ballast_waits_for_in_flight_virtual_free() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "alloc_guard::tests::concurrent_release_ballast_waits_for_in_flight_virtual_free_child",
            "--nocapture",
        ])
        .env("UCL_TEST_BALLAST_IN_FLIGHT", "1")
        .output()
        .unwrap();
    let out = String::from_utf8_lossy(&output.stdout);
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.code() == Some(0) && out.contains("1 passed"),
        "in-flight ballast release test failed (status={:?}): {out}\n{err}",
        output.status.code()
    );
}

#[test]
fn concurrent_release_ballast_waits_for_in_flight_virtual_free_child() {
    if std::env::var_os("UCL_TEST_BALLAST_IN_FLIGHT").is_none() {
        return;
    }
    use std::sync::mpsc;
    use std::time::{Duration, Instant};
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_FREE};

    assert!(set_ballast(64 * 1024), "child process must get fresh ballast");
    let ballast_at = BALLAST_AT.load(Ordering::Acquire);
    assert_ne!(ballast_at, 0);

    TEST_HOLD_BALLAST_FREE.store(true, Ordering::Release);
    let winner = std::thread::spawn(release_ballast);
    let start = Instant::now();
    while !TEST_IN_BALLAST_FREE.load(Ordering::Acquire) {
        assert!(start.elapsed() < Duration::from_secs(5), "winner did not enter release_ballast");
        std::thread::yield_now();
    }
    assert!(!ballast_held());

    // Second caller must reach `Err(BALLAST_RELEASING)` and stay blocked until the winner's
    // `VirtualFree` returns memory to the OS.
    TEST_IN_BALLAST_WAIT.store(false, Ordering::Release);
    let (done_tx, done_rx) = mpsc::channel();
    let waiter = std::thread::spawn(move || {
        let ok = release_ballast();
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let q = unsafe { VirtualQuery(ballast_at as *const _, &mut mbi, std::mem::size_of_val(&mbi)) };
        done_tx.send((ok, q != 0 && mbi.State == MEM_FREE)).unwrap();
    });
    let wait_start = Instant::now();
    while !TEST_IN_BALLAST_WAIT.load(Ordering::Acquire) {
        assert!(wait_start.elapsed() < Duration::from_secs(5), "waiter did not enter BALLAST_RELEASING branch");
        std::thread::yield_now();
    }
    assert!(
        done_rx.try_recv().is_err(),
        "concurrent release_ballast returned before in-flight VirtualFree completed"
    );

    TEST_HOLD_BALLAST_FREE.store(false, Ordering::Release);
    assert!(winner.join().unwrap(), "winner must report ballast freed");
    let (waiter_ok, is_free) = done_rx.recv_timeout(Duration::from_secs(5)).expect("waiter timed out");
    waiter.join().unwrap();
    assert!(waiter_ok, "waiter observing in-flight release must get true to trigger retry");
    assert!(is_free, "ballast memory was not yet MEM_FREE when waiter returned");
    assert!(!release_ballast(), "subsequent call after release completed must return false");
    let rec0 = recovered();
    Ballast.failed(Layout::from_size_align(4096, 8).unwrap(), false, true);
    assert_eq!(recovered(), rec0, "retry success without freeing ballast must not increment recovered");
}

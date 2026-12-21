//! Evidence only on the failed ensure path. Capture the lazy set before releasing LAZY.
//! VirtualQuery is a later observation, not proof of writable backing on Wine.
//! No logging, lookup of caller metadata or VM query under LAZY.

use super::{mark_kind_locked, Sets, PAGE};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_FREE};
use windows_sys::Win32::System::Threading::GetCurrentThreadId;

#[derive(Clone, Copy, Debug)]
pub(super) struct Failure {
    pub(super) page: usize,
    pub(super) err: u32,
    kind: &'static str,
    run_bytes: usize,
}

impl Failure {
    /// The same exclusive lock that attempted the commit is still held here.
    #[cold]
    pub(super) fn locked(g: &Sets, (page, err): (usize, u32), run_bytes: usize) -> Self {
        Self { page, err, kind: mark_kind_locked(g, page), run_bytes }
    }
}

#[derive(Default)]
struct Region {
    bytes: usize,
    error: u32,
    state: u32,
    protect: u32,
    allocation_protect: u32,
    ty: u32,
    region_bytes: usize,
}

impl Region {
    fn query(page: usize) -> Self {
        // Only query metadata. Do not dereference the page or retry a short response.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let len = std::mem::size_of_val(&m);
        let bytes = unsafe { VirtualQuery(page as *const _, &mut m, len) };
        if bytes != len {
            let error = if bytes == 0 { unsafe { GetLastError() } } else { 0 };
            return Self { bytes, error, ..Self::default() };
        }
        Self {
            bytes, error: 0, state: m.State, region_bytes: m.RegionSize,
            // Fields undefined for a free or reserved region are emitted as zero.
            protect: if m.State == MEM_COMMIT { m.Protect } else { 0 },
            allocation_protect: if m.State != MEM_FREE { m.AllocationProtect } else { 0 },
            ty: if m.State != MEM_FREE { m.Type } else { 0 },
        }
    }
}

pub(super) struct Observation {
    failure: Failure,
    region: Region,
    caller: &'static std::panic::Location<'static>,
    thread: u32,
    fatal: bool,
    phys_too: bool,
    requested: usize,
    index: usize,
    ballast: &'static str,
}

impl fmt::Display for Observation {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let phase = if self.fatal { "fatal" } else { "first" };
        let op = if self.phys_too { "ensure" } else { "ensure_sparse" };
        let file = self.caller.file().rsplit(['/', '\\']).next().unwrap_or("?");
        let f = self.failure;
        let r = &self.region;
        write!(out, "commit_evidence phase={phase} tid={} caller={file}:{} op={op} class={} win32={} \
            requested_bytes={} run_bytes={} page_index={} off_2m={:#x} ballast={} \
            vq_bytes={} vq_error={} state={:#x} protect={:#x} allocation_protect={:#x} type={:#x} region_bytes={}",
            self.thread, self.caller.line(), f.kind, f.err, self.requested, f.run_bytes, self.index,
            f.page & ((2 << 20) - 1), self.ballast, r.bytes, r.error, r.state, r.protect,
            r.allocation_protect, r.ty, r.region_bytes)
    }
}

fn admit(counter: &AtomicU64, max: u64) -> bool {
    counter.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| (v < max).then(|| v + 1)).is_ok()
}

#[cold]
#[track_caller]
pub(super) fn capture(f: Failure, start: usize, len: usize, phys_too: bool, fatal: bool) -> Option<Observation> {
    static FIRST: AtomicU64 = AtomicU64::new(0);
    static FATAL: AtomicU64 = AtomicU64::new(0);
    // Keep an independent fatal budget even after many successful recoveries.
    if !(if fatal { admit(&FATAL, 2) } else { admit(&FIRST, 8) }) { return None; }
    let saved = unsafe { GetLastError() };
    let obs = Observation {
        failure: f, thread: unsafe { GetCurrentThreadId() }, caller: std::panic::Location::caller(),
        fatal, phys_too, requested: len, index: f.page.saturating_sub(start) / PAGE,
        ballast: crate::alloc_guard::ballast_phase(), region: Region::query(f.page),
    };
    if !fatal {
        // The recoverable path only uses the existing 1 KiB stack stderr writer.
        crate::alloc_guard::say(format_args!("ucl: kernelx::lazy: {obs}\n"));
    }
    unsafe { SetLastError(saved) };
    Some(obs)
}

/// Include both observations in the existing terminal message. No extra file log calls.
pub(super) struct Reason {
    pub(super) first: Option<Observation>,
    pub(super) fatal: Option<Observation>,
}

impl fmt::Display for Reason {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str("before a kernel call or UCL's write")?;
        if let Some(last) = &self.fatal { write!(out, " {last}")?; }
        if let Some(first) = &self.first { write!(out, " {first}")?; }
        Ok(())
    }
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests {
    use super::*;
    use super::super::{commit_range_locked, ensure, mark, mark_sparse_phys, set_commit_fail_hook,
        set_reclaim_views_hook, COMMIT_FAILED_STATUS};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RESERVE, MEM_RELEASE, PAGE_READWRITE};

    #[test]
    fn lazy_evidence_preserves_the_original_class_after_retry() {
        let mut g = Sets { phys: Default::default(), sparse: Default::default(), sparse_phys: Default::default() };
        for kind in ["phys", "sparse", "sparse_phys"] {
            let base = 0x200000;
            match kind {
                "phys" => g.phys.extend([base, base + PAGE]),
                "sparse" => g.sparse.extend([base, base + PAGE]),
                _ => g.sparse_phys.extend([base, base + PAGE]),
            }
            // All calls are rejected before reaching the OS with our synthetic addresses.
            let _fail = set_commit_fail_hook(|_, _| true);
            let (mut n, mut s, mut runs, mut ballast) = (0, 0, 0, 0);
            let f = unsafe { commit_range_locked(&mut g, base, base + 2 * PAGE, true, &mut n,
                &mut s, &mut runs, &mut ballast, false) }.unwrap_err();
            assert_eq!(mark_kind_locked(&g, base), kind);
            g.phys.clear();
            g.sparse.clear();
            g.sparse_phys.clear();
            assert_eq!((f.kind, f.page, f.run_bytes), (kind, base, 2 * PAGE));
            assert_eq!((n, s, runs, ballast), (0, 0, 0, 0));
        }
    }

    #[test]
    fn lazy_evidence_separate_bounded_budgets() {
        let a = AtomicU64::new(0);
        let b = AtomicU64::new(0);
        assert!(admit(&a, 1));
        assert!(!admit(&a, 1));
        assert!(admit(&b, 1));
        assert!(!admit(&b, 1));
        assert_eq!(a.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn lazy_evidence_preserves_last_error_and_keeps_reason_compact() {
        let failure = Failure { page: PAGE, err: 5, kind: "sparse", run_bytes: PAGE };
        let sentinel = 0x1122_3344;
        unsafe { SetLastError(sentinel) };
        let sample = capture(failure, PAGE, 4096, false, false);
        assert_eq!(unsafe { GetLastError() }, sentinel);
        // Other tests may already have consumed the process-wide diagnostic quota.
        let first = sample.unwrap_or_else(|| Observation {
            failure, region: Region::default(), caller: std::panic::Location::caller(),
            thread: 1, fatal: false, phys_too: false, requested: 4096, index: 0, ballast: "held",
        });
        let fatal = Observation {
            failure, region: Region::default(), caller: first.caller,
            thread: 1, fatal: true, phys_too: false, requested: 4096, index: 0, ballast: "released",
        };
        let reason = Reason { first: Some(first), fatal: Some(fatal) }.to_string();
        assert!(reason.contains("op=ensure_sparse class=sparse win32=5"));
        assert!(!reason.contains("out of memory"));
        assert!(reason.len() < 850, "leave space in alloc_guard::say for the prefix and exit status");
    }

    #[test]
    fn lazy_evidence_observes_virtualquery_without_touching_a_reserved_page() {
        unsafe {
            let r = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE);
            assert!(!r.is_null());
            let m = Region::query(r as usize);
            assert_eq!((m.state, m.protect, m.error), (MEM_RESERVE, 0, 0));
            assert!(m.region_bytes >= PAGE);
            assert_eq!(VirtualAlloc(r, PAGE, MEM_COMMIT, PAGE_READWRITE), r);
            let m = Region::query(r as usize);
            assert_eq!((m.state, m.protect, m.error), (MEM_COMMIT, PAGE_READWRITE, 0));
            assert_ne!(VirtualFree(r, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn lazy_evidence_first_and_fatal_keep_retry_count_and_exit_status() {
        const KEY: &str = "UCL_TEST_LAZY_EVIDENCE";
        let Ok(mode) = std::env::var(KEY) else {
            for mode in ["recover", "fatal"] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "hle::kernelx::lazy::commit_evidence::tests::lazy_evidence_first_and_fatal_keep_retry_count_and_exit_status", "--nocapture"])
                    .env(KEY, mode).output().unwrap();
                let err = String::from_utf8_lossy(&out.stderr);
                assert_eq!(out.status.code(), Some(if mode == "fatal" { COMMIT_FAILED_STATUS } else { 0 }), "{err}");
                assert!(err.contains("commit_evidence phase=first") && err.contains("class=phys")
                    && err.contains("caller=commit_evidence.rs:") && err.contains("ballast=held"), "{err}");
                assert_eq!(err.contains("phase=fatal"), mode == "fatal", "{err}");
                if mode == "fatal" {
                    assert!(err.contains("class=sparse_phys") && err.contains("ballast=released"), "{err}");
                    assert!(err.contains("requested_bytes=17") && err.contains("state=0x2000"), "{err}");
                    assert!(!err.contains("out of memory for a page"), "{err}");
                }
            }
            return;
        };
        unsafe {
            let r = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(r, 0);
            assert!(crate::alloc_guard::set_ballast(PAGE));
            mark(r);
            let count = std::rc::Rc::new(std::cell::Cell::new(0u32));
            let hit = count.clone();
            let fatal = mode == "fatal";
            let _fail = set_commit_fail_hook(move |_, _| {
                hit.set(hit.get() + 1);
                assert!(hit.get() <= 3);
                fatal || hit.get() <= 2
            });
            let _reclaim = set_reclaim_views_hook(move || {
                mark_sparse_phys(r);
                false
            });
            ensure(r + 8, 17);
            assert!(!fatal);
            assert_eq!(count.get(), 3);
            assert!(crate::alloc_guard::ballast_was_released());
            assert_eq!(Region::query(r).state, MEM_COMMIT);
            assert_ne!(VirtualFree(r as *mut _, 0, MEM_RELEASE), 0);
        }
    }
}

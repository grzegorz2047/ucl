//! Pipeline builds in the driver: the call, how many run, and what is tried again when one is refused.
use super::*;

pub(super) type PsoFn = unsafe extern "system" fn(*mut c_void, *const c_void, *const GUID, *mut *mut c_void) -> HRESULT;

pub(super) unsafe fn finish_pso(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    // built in the call on one of the title's threads (no stand-in): the driver's time is not
    // the title's (`pso_async::title_held`); a worker's build holds nobody
    let _in_pc = (!super::super::pso_async::building_here()).then(super::super::pso_async::pc_call);
    let mut hr = driver_pso(f, this, desc, riid, ppv);
    if hr == E_NOINTERFACE {
        let iid = pc_iid(Kind::PipelineState);
        hr = driver_pso(f, this, desc, &iid, ppv);
    }
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        adopt(*ppv, Kind::PipelineState);
    }
    hr
}

/// Adopt a native pipeline loaded from `ID3D12PipelineLibrary` so its final `Release` runs
/// `pso_release` / `forget_pso` just like `finish_pso`.
///
/// Serialized because `ID3D12PipelineLibrary1::Load*` can return the exact same COM object
/// pointer concurrently on multiple threads; serializing `adopt` ensures only the first caller
/// patches the vtable while concurrent callers observe `is_ext` cleanly.
pub(super) unsafe fn adopt_library_pso(pso: ID3D12PipelineState) -> *mut c_void {
    static ADOPT_LIBRARY_LOCK: Mutex<()> = Mutex::new(());
    let raw = pso.into_raw();
    let _guard = ADOPT_LIBRARY_LOCK.lock().unwrap();
    adopt(raw, Kind::PipelineState);
    raw
}

thread_local! {
    /// the driver ran out of memory on a pipeline with heap windows (`with_switch_fallback`)
    static HEAP_WINDOW_OOM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// heap-window driver calls still to fail with E_OUTOFMEMORY (`inject_heap_window_oom`)
static INJECTED_OOM: AtomicU64 = AtomicU64::new(0);
/// pipelines built in the switch form after the driver refused them with heap windows
static SWITCH_FORM_RETRIES: AtomicU64 = AtomicU64::new(0);

/// Tests: the next `n` driver pipeline calls with heap windows fail with E_OUTOFMEMORY without
/// reaching the driver (0 stops it), as NVIDIA 616.92 refuses some big retail programs (#156).
#[doc(hidden)]
pub fn inject_heap_window_oom(n: u64) {
    INJECTED_OOM.store(n, Ordering::SeqCst);
}

/// Pipelines built in the switch form because the driver refused them with heap windows.
pub fn switch_form_retries() -> u64 {
    SWITCH_FORM_RETRIES.load(Ordering::Relaxed)
}

/// Driver pipeline builds for the window title: every `Create*PipelineState` call UCL makes
/// (`driver_pso`, on a worker or on a title thread) while it runs and once done, and the huge ones
/// waiting for their slot (`driver_compile_identified`). A call given a driver blob of an earlier
/// build (`BLOB_SUPPLIED`) is a load, not a build, and is not counted.
pub(super) struct DriverBuilds {
    building: AtomicUsize,
    blob_building: AtomicUsize,
    waiting: AtomicUsize,
    done: AtomicUsize,
}

pub(super) static DRIVER_BUILDS: DriverBuilds = DriverBuilds::new();

thread_local! {
    /// this thread's driver call is given a driver blob (`driver_compile_identified`)
    pub(super) static BLOB_SUPPLIED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) struct BlobSupplied(bool);

impl BlobSupplied {
    pub(super) fn set(supplied: bool) -> Self {
        Self(BLOB_SUPPLIED.with(|b| b.replace(supplied)))
    }
}

impl Drop for BlobSupplied {
    fn drop(&mut self) {
        BLOB_SUPPLIED.with(|b| b.set(self.0));
    }
}

/// One counted build or wait: undone when dropped (a build also counts as done then).
pub(super) struct Counted<'a>(&'a AtomicUsize, Option<&'a AtomicUsize>);

impl Drop for Counted<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
        if let Some(done) = self.1 {
            done.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl DriverBuilds {
    pub(super) const fn new() -> Self {
        Self {
            building: AtomicUsize::new(0),
            blob_building: AtomicUsize::new(0),
            waiting: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
        }
    }

    pub(super) fn building(&self) -> Counted<'_> {
        self.building.fetch_add(1, Ordering::Relaxed);
        Counted(&self.building, Some(&self.done))
    }

    pub(super) fn blob_building(&self) -> Counted<'_> {
        self.blob_building.fetch_add(1, Ordering::Relaxed);
        Counted(&self.blob_building, None)
    }

    pub(super) fn waiting(&self) -> Counted<'_> {
        self.waiting.fetch_add(1, Ordering::Relaxed);
        Counted(&self.waiting, None)
    }

    pub(super) fn counts(&self) -> (usize, usize, usize) {
        (self.building.load(Ordering::Relaxed), self.waiting.load(Ordering::Relaxed), self.done.load(Ordering::Relaxed))
    }

    pub(super) fn blob_building_count(&self) -> usize {
        self.blob_building.load(Ordering::Relaxed)
    }
}

/// Driver pipeline builds (running now, waiting for a huge-compile slot, done so far), for the
/// window title. Counts cold compiles only (excluding cached-blob loads).
pub fn driver_build_counts() -> (usize, usize, usize) {
    DRIVER_BUILDS.counts()
}

/// Driver pipeline calls currently running with a supplied cached blob (counted separately so
/// telemetry/overlay stay truthful under low RAM without tripping `BulkCompile` phase detection).
pub fn driver_blob_building_count() -> usize {
    DRIVER_BUILDS.blob_building_count()
}

/// A driver pipeline call; E_OUTOFMEMORY while this thread translates with heap windows is
/// noted for `with_switch_fallback`.
pub(super) unsafe fn driver_pso(f: PsoFn, this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let _build = if BLOB_SUPPLIED.with(|b| b.get()) {
        DRIVER_BUILDS.blob_building()
    } else {
        DRIVER_BUILDS.building()
    };
    let heap = crate::gpu::recomp::pso::mem_windows() & crate::gpu::recomp::HEAP_WINDOWS != 0;
    let injected = heap && INJECTED_OOM.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1)).is_ok();
    let hr = if injected {
        E_OUTOFMEMORY
    } else {
        let _stall = crate::stall::span(crate::stall::StallKind::DriverCompile);
        f(this, desc, riid, ppv)
    };
    if hr == E_OUTOFMEMORY && heap {
        HEAP_WINDOW_OOM.with(|o| o.set(true));
    }
    hr
}

/// Build a translated pipeline (`build`: a `translated_*` path); when the driver ran out of
/// memory on it with heap windows, translate it again in the switch form and build that.
/// NVIDIA 616.92 refuses some big programs whose heap index depends on the window with
/// E_OUTOFMEMORY in under a second, and builds the same programs in the switch form (#156).
pub(super) fn with_switch_fallback<R>(mut build: impl FnMut() -> R) -> R {
    HEAP_WINDOW_OOM.with(|o| o.set(false));
    let r = build();
    if !HEAP_WINDOW_OOM.with(|o| o.replace(false)) {
        return r;
    }
    // (with more than 4 windows too: the switch form reaches windows 0..3 through the root UAVs,
    // `pso::mem_windows`; addresses in the other windows read 0 in that pipeline only)
    let n = SWITCH_FORM_RETRIES.fetch_add(1, Ordering::Relaxed);
    if n < 5 || n % 100 == 0 {
        crate::xlog_warn!("D3D12.X: the driver ran out of memory on a pipeline with heap windows – building it in the switch form ({} so far)", n + 1);
    }
    crate::gpu::recomp::pso::in_switch_form(build)
}

thread_local! {
    /// translation errors noted during a cached-only attempt (`attempt`)
    static ATTEMPT_NOTES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run a translated-pipeline path without compiling (`dxc::cached_only`): (its result, whether
/// a shader was not compiled yet). Errors it noted count only when nothing was missing.
pub(super) fn attempt<R>(f: impl FnOnce() -> R) -> (R, bool) {
    let (r, missed) = crate::gpu::recomp::dxc::cached_only(f);
    let notes = ATTEMPT_NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    if !missed {
        notes.into_iter().for_each(note_translation_error);
    }
    (r, missed)
}

pub(super) fn note_translation_error(e: String) {
    // a refusal `with_switch_fallback` builds again in the switch form (it says so itself)
    if HEAP_WINDOW_OOM.with(|o| o.get()) {
        return;
    }
    if crate::gpu::recomp::dxc::in_cached_only() {
        ATTEMPT_NOTES.with(|n| n.borrow_mut().push(e));
        return;
    }
    // each different reason once (the first five only hid a retail game's "mesh pipeline with
    // AS" behind five earlier ones)
    let mut g = TRANSLATE_ERRORS.lock().unwrap();
    if g.len() < 40 && !g.contains(&e) {
        crate::xlog_warn!("D3D12.X: console shaders in the PSO without a translation: {e}");
        g.push(e);
    }
}

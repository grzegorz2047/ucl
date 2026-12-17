#![cfg(feature = "t-d3d12x-bind-pso")]
use super::*;

mod coalescing;
mod eviction_candidates;
mod eviction_ledger;
mod generations;
mod pressure;
mod rebuilds;
mod rehydration;
mod resolution;
mod restoration;
mod used_sets;
mod waits;
mod workers;

#[repr(C)]
struct RebuildFakePso {
    vtable: *const usize,
    refs: AtomicUsize,
}

unsafe extern "system" fn rebuild_fake_add_ref(this: *mut std::ffi::c_void) -> u32 {
    (*(this as *mut RebuildFakePso)).refs.fetch_add(1, Ordering::Relaxed) as u32 + 1
}

unsafe extern "system" fn rebuild_fake_release(this: *mut std::ffi::c_void) -> u32 {
    (*(this as *mut RebuildFakePso)).refs.fetch_sub(1, Ordering::Relaxed) as u32 - 1
}

/// Serializes tests that touch the process-global `pipeline_restoration_coordinator()`.
/// Reconciles on entry so a test never inherits terminal receipts from an earlier one.
static PIPELINE_RESTORATION_TEST_LOCK: Mutex<()> = Mutex::new(());

fn pipeline_restoration_test_guard() -> std::sync::MutexGuard<'static, ()> {
    let guard = PIPELINE_RESTORATION_TEST_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    reconcile_pipeline_restorations();
    guard
}

/// Waits until nobody holds a reference on these fakes of the test's stack any more: a worker that
/// restored one lets go of its own a moment after the test has the result, and the restoration keeps
/// one until it is reconciled (a title's next request does that; here nobody else asks again).
/// With `pipeline_restoration_test_guard` held.
fn wait_until_released(fakes: &[&RebuildFakePso]) {
    let start = std::time::Instant::now();
    while fakes.iter().any(|fake| fake.refs.load(Ordering::Acquire) != 0) {
        let left: Vec<_> = fakes.iter().map(|fake| fake.refs.load(Ordering::Acquire)).collect();
        assert!(start.elapsed() < std::time::Duration::from_secs(30), "references left: {left:?}");
        reconcile_pipeline_restorations();
        std::thread::yield_now();
    }
}

thread_local! {
    static RESTORE_REENTER_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static EVICTION_RELEASE_PROBE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct EvictionReleaseProbe {
    done: *const Mutex<bool>,
    rebuild: *const Mutex<RebuildState>,
    generation: *const Mutex<GenerationSlot<ID3D12PipelineState>>,
    admission: *const Mutex<()>,
    timestamp_access: *const AtomicUsize,
    observer: *const Mutex<PressureObserver>,
    pressure_stats: *const PipelinePressureCounters,
}

unsafe extern "system" fn rebuild_reenter_release(this: *mut std::ffi::c_void) -> u32 {
    let remaining = rebuild_fake_release(this);
    if remaining == 0 {
        RESTORE_REENTER_ATTEMPTS.with(|address| if address.get() != 0 { assert!(
            (&*(address.get() as *const Mutex<Vec<Arc<RestorationAttempt>>>)).try_lock().is_ok(),
            "final native drop ran under the attempts lock",
        ) });
        EVICTION_RELEASE_PROBE.with(|address| if address.get() != 0 {
            let probe = &*(address.get() as *const EvictionReleaseProbe);
            assert!((&*probe.done).try_lock().is_ok());
            assert!((&*probe.rebuild).try_lock().is_ok());
            assert!((&*probe.generation).try_lock().is_ok());
            assert!((&*probe.admission).try_lock().is_ok());
            assert_eq!((&*probe.timestamp_access).load(Ordering::Acquire), 0);
            if !probe.observer.is_null() {
                assert!((&*probe.observer).try_lock().is_ok(),
                    "final native drop ran under the pressure observer lock");
            }
            if !probe.pressure_stats.is_null() {
                assert_eq!((&*probe.pressure_stats).generation_owners_released.load(Ordering::Relaxed), 0,
                    "generation release was counted before its COM owner dropped");
            }
        });
    }
    remaining
}

fn pressure_sample(turn: u64, usage: u64) -> PressureSample {
    PressureSample {
        observed_turn: turn,
        segment: super::super::memory_report::Segment { usage, budget: 100 },
    }
}

fn ledger_build() -> Arc<Build> {
    Arc::new(Build::new(Box::new(|| 0), false))
}

fn ledger_native(id: u64) -> LedgerNativeGeneration {
    LedgerNativeGeneration { id, identity: id as usize + 0x1000 }
}

fn completed_recipe_build_as(recipe: &Recipe, kind: PipelineKind) -> Arc<Build> {
    let build = Arc::new(Build::new_keyed_kind(
        recipe.initial_job(), false, None, Some(recipe.clone()), kind,
    ));
    let job = build.job.lock().unwrap().take().unwrap();
    complete(&build, job());
    build
}

fn completed_recipe_build(recipe: &Recipe) -> Arc<Build> {
    completed_recipe_build_as(recipe, PipelineKind::Compute)
}

fn selected_candidate(build: &Arc<Build>) -> SelectedEvictionCandidate {
    SelectedEvictionCandidate {
        candidate: resident_candidate(build).unwrap(), unused_frames: 100, resident_frames: 100,
    }
}

fn structured_pending(build: Arc<Build>, compute: bool) -> Arc<Pending> {
    Arc::new(Pending {
        build,
        driver: AtomicUsize::new(0),
        compute,
        key: 0,
        manifest_recipe: AtomicU64::new(0),
        track_used: true,
        used: AtomicBool::new(false),
        late: AtomicBool::new(false),
        spared: AtomicBool::new(false),
        on_use: Mutex::new(None),
    })
}

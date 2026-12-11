//! What the benchmark of the pipeline resolution is given: the real resolver over counted objects that are no pipelines.
use super::*;

/// Opaque fixture for the feature-gated pipeline-resolution microbenchmark. It uses the real
/// retained resolver with prewarmed fake COM owners, but starts no workers and calls no driver.
#[cfg(feature = "pipeline-resolution-bench")]
#[doc(hidden)]
pub struct PipelineResolutionBench {
    retained_ready: PipelineResolution,
    retained_ready_recipe_tracked: PipelineResolution,
    initial_completed: PipelineResolution,
    initial_unpromoted_shared: PipelineResolution,
    initial_unpromoted_distinct: Vec<PipelineResolution>,
    registry_original: usize,
    registry_pending: Arc<Pending>,
    tracked_build: Arc<Build>,
    _raw_owners: Vec<ID3D12PipelineState>,
    _natives: Vec<Box<PipelineResolutionBenchPso>>,
    _vtable: Box<[usize; 3]>,
}

#[cfg(feature = "pipeline-resolution-bench")]
#[repr(C)]
struct PipelineResolutionBenchPso {
    vtable: *const usize,
    refs: AtomicUsize,
}

// The benchmark vtable is immutable and its only mutable state is atomic reference counting.
#[cfg(feature = "pipeline-resolution-bench")]
unsafe impl Send for PipelineResolutionBenchPso {}
#[cfg(feature = "pipeline-resolution-bench")]
unsafe impl Sync for PipelineResolutionBenchPso {}

#[cfg(feature = "pipeline-resolution-bench")]
unsafe extern "system" fn pipeline_resolution_bench_add_ref(this: *mut std::ffi::c_void) -> u32 {
    (*(this as *mut PipelineResolutionBenchPso)).refs.fetch_add(1, Ordering::Relaxed) as u32 + 1
}

#[cfg(feature = "pipeline-resolution-bench")]
unsafe extern "system" fn pipeline_resolution_bench_release(this: *mut std::ffi::c_void) -> u32 {
    (*(this as *mut PipelineResolutionBenchPso)).refs.fetch_sub(1, Ordering::Relaxed) as u32 - 1
}

/// Distinct exact-generation identities backed by one fake COM object. Field order keeps every
/// generation owner alive only while the fake object and its vtable still exist.
#[cfg(feature = "pipeline-resolution-bench")]
pub(in crate::hle::d3d12x) struct NativeGenerationBenchSet {
    generations: Vec<NativeGeneration>,
    _raw_owner: ID3D12PipelineState,
    _native: Box<PipelineResolutionBenchPso>,
    _vtable: Box<[usize; 3]>,
}

#[cfg(feature = "pipeline-resolution-bench")]
impl NativeGenerationBenchSet {
    pub(in crate::hle::d3d12x) fn new(count: usize) -> Self {
        assert!(count != 0);
        let vtable = Box::new([
            0,
            pipeline_resolution_bench_add_ref as usize,
            pipeline_resolution_bench_release as usize,
        ]);
        let mut native = Box::new(PipelineResolutionBenchPso {
            vtable: vtable.as_ptr(),
            refs: AtomicUsize::new(1),
        });
        let raw = (&mut *native as *mut PipelineResolutionBenchPso).cast::<std::ffi::c_void>();
        let raw_owner = unsafe { ID3D12PipelineState::from_raw(raw) };
        let generations = (0..count)
            .map(|index| NativeGeneration {
                generation: Arc::new(Generation {
                    id: index as u64 + 1,
                    raw: raw as usize,
                    _owner: raw_owner.clone(),
                    pressure_release: Default::default(),
                }),
                recipe: Weak::new(),
            })
            .collect();
        Self { generations, _raw_owner: raw_owner, _native: native, _vtable: vtable }
    }

    pub(in crate::hle::d3d12x) fn get(&self, index: usize) -> NativeGeneration {
        self.generations[index].clone()
    }
}

#[cfg(feature = "pipeline-resolution-bench")]
impl PipelineResolutionBench {
    pub fn new() -> Self {
        let vtable = Box::new([
            0,
            pipeline_resolution_bench_add_ref as usize,
            pipeline_resolution_bench_release as usize,
        ]);
        let mut natives = Vec::new();
        let mut raw_owners = Vec::new();
        let mut raws = Vec::new();
        for index in 0..4 {
            let mut native = Box::new(PipelineResolutionBenchPso {
                vtable: vtable.as_ptr(),
                refs: AtomicUsize::new(1),
            });
            let raw = (&mut *native as *mut PipelineResolutionBenchPso).cast::<std::ffi::c_void>();
            if index < 3 {
                raw_owners.push(unsafe { ID3D12PipelineState::from_raw(raw) });
            }
            raws.push(raw as usize);
            natives.push(native);
        }

        let make_pending = || Arc::new(Pending {
            build: Arc::new(Build::new(Box::new(|| 0), false)),
            driver: AtomicUsize::new(0),
            compute: false,
            key: 0,
            manifest_recipe: AtomicU64::new(0),
            track_used: true,
            used: AtomicBool::new(false),
            late: AtomicBool::new(false),
            spared: AtomicBool::new(false),
            on_use: Mutex::new(None),
        });
        let finish = |pending: &Pending, raw| {
            drop(pending.build.job.lock().unwrap().take());
            let done = pending.build.done.lock().unwrap();
            pending.build.real.store(raw, Ordering::Release);
            pending.build.publish_completed(done);
        };

        let ready_pending = make_pending();
        finish(&ready_pending, raws[0]);
        let retained_ready = PipelineResolution(classify_retained(raws[0] ^ 0x101, &ready_pending), ready_pending.compute, UnavailableSet::Poison);
        assert!(matches!(&retained_ready.0, StructuredResolve::Ready { .. }));

        let tracked_raw = raws[3];
        let tracked_recipe = Recipe::new(move || tracked_raw);
        let tracked_build = Arc::new(Build::new_keyed_kind(
            tracked_recipe.initial_job(), false, None, Some(tracked_recipe), PipelineKind::Compute,
        ));
        let tracked_job = tracked_build.job.lock().unwrap().take().unwrap();
        complete(&tracked_build, tracked_job());
        let tracked_pending = Arc::new(Pending {
            build: tracked_build.clone(),
            driver: AtomicUsize::new(0),
            compute: true,
            key: 0,
            manifest_recipe: AtomicU64::new(0),
            track_used: true,
            used: AtomicBool::new(false),
            late: AtomicBool::new(false),
            spared: AtomicBool::new(false),
            on_use: Mutex::new(None),
        });
        let retained_ready_recipe_tracked = PipelineResolution(
            classify_retained(tracked_raw ^ 0x505, &tracked_pending),
            tracked_pending.compute,
            UnavailableSet::Omit,
        );
        assert!(matches!(&retained_ready_recipe_tracked.0, StructuredResolve::Ready { .. }));
        let _ = Self::consume(retained_ready_recipe_tracked.resolve_for_emission());
        assert!(tracked_build.candidate_queued.load(Ordering::Acquire));

        let initial_pending = make_pending();
        let initial_completed = PipelineResolution(classify_retained(raws[1] ^ 0x202, &initial_pending), initial_pending.compute, UnavailableSet::Poison);
        assert!(matches!(&initial_completed.0, StructuredResolve::Initial { .. }));
        finish(&initial_pending, raws[1]);
        let _ = Self::consume(initial_completed.resolve_for_emission());

        let make_unpromoted = || {
            let pending = make_pending();
            let resolution = PipelineResolution(classify_retained(raws[1] ^ 0x303, &pending), pending.compute, UnavailableSet::Poison);
            finish(&pending, raws[1]);
            resolution
        };
        let initial_unpromoted_shared = make_unpromoted();
        let initial_unpromoted_distinct = (0..8).map(|_| make_unpromoted()).collect();

        let registry_pending = make_pending();
        finish(&registry_pending, raws[2]);
        let registry_original = raws[2] ^ 0x404;
        assert!(PENDING.insert(registry_original, registry_pending.clone()).is_none());
        let registry_warm = begin_pipeline_resolution(registry_original).expect("benchmark registry fixture");
        let _ = Self::consume(registry_warm.resolve_for_emission());

        Self {
            retained_ready,
            retained_ready_recipe_tracked,
            initial_completed,
            initial_unpromoted_shared,
            initial_unpromoted_distinct,
            registry_original,
            registry_pending,
            tracked_build,
            _raw_owners: raw_owners,
            _natives: natives,
            _vtable: vtable,
        }
    }

    #[inline(never)]
    pub fn retained_ready(&self) -> usize {
        Self::consume(self.retained_ready.resolve_for_emission())
    }

    #[inline(never)]
    pub fn retained_ready_recipe_tracked(&self) -> usize {
        Self::consume(self.retained_ready_recipe_tracked.resolve_for_emission())
    }

    pub(in crate::hle::d3d12x) fn retained_resolution(&self) -> PipelineResolution {
        self.retained_ready.clone()
    }

    #[inline(never)]
    pub fn registry_ready(&self) -> usize {
        let resolution = begin_pipeline_resolution(self.registry_original).expect("benchmark registry fixture disappeared");
        Self::consume(resolution.resolve_for_emission())
    }

    #[inline(never)]
    pub fn initial_completed(&self) -> usize {
        Self::consume(self.initial_completed.resolve_for_emission())
    }

    #[inline(never)]
    pub fn initial_completed_dispatch(&self) -> usize {
        if self.initial_completed.submit_demand_pending() {
            return 0;
        }
        Self::consume(self.initial_completed.resolve_for_emission())
    }

    #[inline(never)]
    pub fn initial_unpromoted_shared_probe(&self) -> bool {
        self.initial_unpromoted_shared.submit_demand_pending()
    }

    #[inline(never)]
    pub fn initial_unpromoted_distinct_probe(&self, worker: usize) -> bool {
        self.initial_unpromoted_distinct[worker % self.initial_unpromoted_distinct.len()].submit_demand_pending()
    }

    #[inline(never)]
    pub fn initial_promoted_probe(&self) -> bool {
        self.initial_completed.submit_demand_pending()
    }

    fn consume(choice: PipelineChoice) -> usize {
        match choice {
            PipelineChoice::Available { raw, generation } => raw.rotate_left(13) ^ generation.id() as usize,
            PipelineChoice::Unavailable => panic!("benchmark pipeline became unavailable"),
        }
    }
}

#[cfg(feature = "pipeline-resolution-bench")]
impl Drop for PipelineResolutionBench {
    fn drop(&mut self) {
        let removed = PENDING.remove(self.registry_original).expect("benchmark registry fixture disappeared");
        assert!(Arc::ptr_eq(&removed, &self.registry_pending));
        release(self.tracked_build.real.swap(0, Ordering::AcqRel));
    }
}

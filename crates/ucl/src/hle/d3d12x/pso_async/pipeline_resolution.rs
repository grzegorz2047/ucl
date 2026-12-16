//! The decision about a pipeline that command lists keep, and the choices they get from it.
use super::*;

/// Opaque retained resolver decision carried by command-list state.
/// Immutable compute kind and unavailable-Set policy are retained across address reuse/release.
#[allow(dead_code)] // consumed by a later emission stage; retaining it pins exact identity now
#[derive(Clone)]
pub(in crate::hle::d3d12x) struct PipelineResolution(
    pub(super) StructuredResolve<PIPELINE_RESOLUTION_RECEIPTS>, pub(super) bool, pub(super) UnavailableSet,
);

#[derive(Clone, Copy)]
pub(super) enum UnavailableSet { Omit, Poison }

pub(super) fn unavailable_set(pending: &Pending) -> UnavailableSet {
    if pending.build.is_evictable() { UnavailableSet::Omit } else { UnavailableSet::Poison }
}

/// Generation-aware emission result. `Unavailable` is fail-closed: emission must never recover
/// by looking up the title address again after this retained identity was selected.
#[allow(dead_code)] // consumed by the later command-list integration stage
pub(in crate::hle::d3d12x) enum PipelineChoice {
    Available { raw: usize, generation: NativeGeneration },
    Unavailable,
}

#[allow(dead_code)] // consumed by the ExecuteIndirect integration stage
pub(in crate::hle::d3d12x) enum IndirectPipelineChoice {
    Exact { raw: usize, generation: NativeGeneration },
    InitialFallback { raw: usize, bound_unbuilt: bool },
    Unavailable,
}

/// Retained native command-list bind decision. Exact owns the selected generation;
/// InitialFallback is legal only for this snapshot's still-live initial build. Activation must
/// apply each API's fail-closed Unavailable behavior without registry relookup or stale fallback.
#[allow(dead_code)] // consumed by the native command-list bind integration stage
pub(in crate::hle::d3d12x) enum NativePipelineChoice {
    Exact { raw: usize, generation: NativeGeneration },
    InitialFallback { raw: usize, bound_unbuilt: bool },
    Unavailable,
}

#[derive(Clone, Copy)]
#[allow(dead_code)] // consumed by the native command-list bind integration stage
pub(in crate::hle::d3d12x) enum NativePipelineBindMode { Lazy, ForBind }

/// Wrap one nonblocking decision without exposing coordinator or receipt types to command-list
/// state. This does not start workers and never runs a queued driver build on the caller.
#[allow(dead_code)] // activated with the later restoration-request stage
pub(super) fn begin_pipeline_resolution_on<const E: usize>(
    original: usize,
    pending: &Arc<Pending>,
    coordinator: &RestorationCoordinator<E, PIPELINE_RESOLUTION_RECEIPTS>,
    q: &BuildQueue,
) -> PipelineResolution {
    PipelineResolution(
        classify_structured_on(original, pending, coordinator, q),
        pending.compute, unavailable_set(pending),
    )
}

/// Classify a bind without waiting or running driver work. Worker startup, consumption of the
/// decision, and pressure policy remain separate stages.
pub(in crate::hle::d3d12x) fn begin_pipeline_resolution(original: usize) -> Option<PipelineResolution> {
    let pending = entry(original)?;
    Some(PipelineResolution(
        classify_retained(original, &pending), pending.compute, unavailable_set(&pending),
    ))
}

impl PipelineResolution {
    #[allow(dead_code)] // consumed by the ExecuteIndirect integration stage
    pub(in crate::hle::d3d12x) fn is_compute(&self) -> bool { self.1 }

    /// Whether every later consumer is retained-resolution emission and therefore fails closed
    /// when this identity is unavailable. Other pipeline kinds must poison a successful recording.
    pub(in crate::hle::d3d12x) fn unavailable_is_emission_guarded(&self) -> bool {
        matches!(self.2, UnavailableSet::Omit)
    }

    /// Select a native bind from this retained identity only. Lazy never waits; ForBind keeps
    /// the existing bounded compute wait while graphics remains lazy.
    #[allow(dead_code)] // consumed by the native command-list bind integration stage
    pub(in crate::hle::d3d12x) fn select_for_native_bind(
        &self, mode: NativePipelineBindMode,
    ) -> NativePipelineChoice {
        self.select_for_native_bind_with_budget(
            mode,
            budget_for(self.1, wait_budget(), None, cs_wait_budget()),
        )
    }

    #[allow(dead_code)] // testable policy core for the next integration stage
    pub(super) fn select_for_native_bind_with_budget(
        &self, mode: NativePipelineBindMode, budget: Option<std::time::Duration>,
    ) -> NativePipelineChoice {
        if let StructuredResolve::Initial { original, pending, promoted, .. } = &self.0 {
            if let Some(generation) = promoted.get() {
                pending.note_resident_use();
                return native_exact(generation.clone());
            }
            if pending.build.owners.load(Ordering::Acquire) == 0
                || pending.build.orphan.load(Ordering::Acquire)
            {
                return NativePipelineChoice::Unavailable;
            }
            let raw = match mode {
                NativePipelineBindMode::ForBind if self.1 => {
                    pending.note_use();
                    resolve_wait_pending(pending, *original, budget)
                }
                NativePipelineBindMode::Lazy | NativePipelineBindMode::ForBind => {
                    resolve_pending(pending, *original)
                }
            };
            let bound_unbuilt = pending.bound_unbuilt(*original, raw);
            let (raw, generation, stale_fallback) =
                pin_resolved(*original, pending, raw, bound_unbuilt);
            return match (generation, stale_fallback) {
                (Some(generation), _) => promote_native_choice(promoted, generation),
                (None, false) => finish_native_initial_choice(
                    promoted, pending,
                    NativePipelineChoice::InitialFallback { raw, bound_unbuilt },
                ),
                (None, true) => finish_native_initial_choice(
                    promoted, pending, NativePipelineChoice::Unavailable,
                ),
            };
        }
        match (&self.0, mode) {
            (StructuredResolve::Ready { pending, pin: Some(generation), .. }, _) => {
                pending.note_resident_use();
                native_exact(generation.clone())
            }
            (StructuredResolve::Deferred { pending, .. }, _) => {
                if pending.build.owners.load(Ordering::Acquire) == 0
                    || pending.build.orphan.load(Ordering::Acquire)
                {
                    NativePipelineChoice::Unavailable
                } else {
                    RestorationDemand::resident(pending).map_or(
                        NativePipelineChoice::Unavailable,
                        |generation| {
                            pending.note_resident_use();
                            native_exact(generation)
                        },
                    )
                }
            }
            _ => NativePipelineChoice::Unavailable,
        }
    }

    #[allow(dead_code)] // consumed by the ExecuteIndirect integration stage
    pub(in crate::hle::d3d12x) fn resolve_for_indirect(&self) -> IndirectPipelineChoice {
        self.resolve_for_indirect_with_budgets(wait_budget(), gfx_wait_budget(), cs_wait_budget())
    }

    pub(super) fn resolve_for_indirect_with_budgets(
        &self,
        all: Option<std::time::Duration>,
        gfx: Option<std::time::Duration>,
        cs: Option<std::time::Duration>,
    ) -> IndirectPipelineChoice {
        if let StructuredResolve::Initial { original, pending, promoted, .. } = &self.0 {
            if let Some(generation) = promoted.get() {
                pending.note_resident_use();
                return IndirectPipelineChoice::Exact {
                    raw: generation.raw(), generation: generation.clone(),
                };
            }
            if pending.build.owners.load(Ordering::Acquire) == 0
                || pending.build.orphan.load(Ordering::Acquire)
            {
                return IndirectPipelineChoice::Unavailable;
            }
            pending.note_use();
            let bound = resolve_wait_pending_budgets(pending, *original, all, gfx, cs);
            let bound_unbuilt = pending.bound_unbuilt(*original, bound);
            let (raw, generation, stale_fallback) = pin_resolved(
                *original, pending, bound, bound_unbuilt,
            );
            return match (generation, stale_fallback) {
                (Some(generation), _) => {
                    promote_indirect_initial_choice(promoted, generation)
                }
                (None, false) => finish_indirect_initial_choice(
                    promoted, pending,
                    IndirectPipelineChoice::InitialFallback { raw, bound_unbuilt },
                ),
                (None, true) => finish_indirect_initial_choice(
                    promoted, pending, IndirectPipelineChoice::Unavailable,
                ),
            };
        }
        match self.resolve_for_emission() {
            PipelineChoice::Available { raw, generation } => {
                IndirectPipelineChoice::Exact { raw, generation }
            }
            PipelineChoice::Unavailable => IndirectPipelineChoice::Unavailable,
        }
    }

    #[cfg(test)]
    pub(super) fn resolve_for_indirect_with_budget(
        &self, budget: Option<std::time::Duration>,
    ) -> IndirectPipelineChoice {
        self.resolve_for_indirect_with_budgets(budget, None, None)
    }

    /// Whether submit can move exact work off recording without looking up the title address.
    pub(in crate::hle::d3d12x) fn submit_demand_pending(&self) -> bool {
        matches!(&self.0, StructuredResolve::Initial { pending, bound_unbuilt: true, promoted, .. }
            if promoted.get().is_none()
                && pending.build.owners.load(Ordering::Acquire) != 0
                && !pending.build.orphan.load(Ordering::Acquire)
                && !pending.build.completed.load(Ordering::Acquire))
            || matches!(&self.0, StructuredResolve::Deferred { restoration, .. }
                if !restoration.demanded.load(Ordering::Acquire))
    }

    pub(in crate::hle::d3d12x) fn is_deferred_restoration(&self) -> bool {
        matches!(&self.0, StructuredResolve::Deferred { .. })
    }

    /// Publish exact demand before a deferred submit. Initial work is promoted as before; an
    /// evicted generation creates or promotes one coordinator attempt on normal workers.
    pub(in crate::hle::d3d12x) fn need_by_submit(&self) -> bool {
        match &self.0 {
            StructuredResolve::Initial { pending, bound_unbuilt: true, promoted, .. } => {
                if promoted.get().is_none()
                    && pending.build.owners.load(Ordering::Acquire) != 0
                    && !pending.build.orphan.load(Ordering::Acquire)
                {
                    need_pending_by_submit(pending);
                }
                true
            }
            StructuredResolve::Deferred { pending, restoration, .. } => {
                if restoration.demanded.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
                    return false;
                }
                let _ = restoration.request(pending);
                true
            }
            _ => false,
        }
    }

    /// Exact completed generation safe to pass as a native Reset initial pipeline. An unfinished
    /// or unavailable retained identity returns None instead of consulting its reusable address.
    pub(in crate::hle::d3d12x) fn ready_for_reset(&self) -> Option<(usize, NativeGeneration)> {
        match &self.0 {
            StructuredResolve::Ready { pending, raw, pin: Some(generation), .. } => {
                pending.note_resident_use();
                Some((*raw, generation.clone()))
            }
            StructuredResolve::Initial { pending, promoted, .. } => {
                promoted.get().map(|generation| {
                    pending.note_resident_use();
                    (generation.raw(), generation.clone())
                })
            }
            _ => None,
        }
    }

    /// Resolve this bind's retained identity for correctness-critical emission. No branch looks
    /// up `original` in the registry: an address reused since the bind cannot redirect the wait.
    /// An evicted generation waits only on the exact ticket retained by this bind.
    #[allow(dead_code)] // consumed by the later command-list integration stage
    pub(in crate::hle::d3d12x) fn resolve_for_emission(&self) -> PipelineChoice {
        match &self.0 {
            StructuredResolve::Ready { pending, raw, pin: Some(generation), .. } => {
                pending.note_resident_use();
                PipelineChoice::Available { raw: *raw, generation: generation.clone() }
            }
            StructuredResolve::Initial { original, pending, promoted, .. } => {
                if let Some(generation) = promoted.get() {
                    pending.note_resident_use();
                    return PipelineChoice::Available { raw: generation.raw(), generation: generation.clone() };
                }
                promote_initial_choice(promoted, resolve_retained_for_emission(*original, pending))
            }
            StructuredResolve::Deferred { pending, restoration, .. } => {
                let generation = match restoration.request(pending) {
                    DeferredDemand::Ready(generation) => Some(generation),
                    DeferredDemand::Restoring(ticket) => ticket.wait_and_take_pin_for(Some(pending)).ok(),
                    DeferredDemand::Failed(failure) => { let _terminal = failure; None }
                }.or_else(|| RestorationDemand::resident(pending));
                // Clone/take the exact success pin above before terminal reconciliation can drop
                // the coordinator's attempt owner.
                reconcile_pipeline_restorations();
                generation.map_or(PipelineChoice::Unavailable, |generation| {
                    pending.note_resident_use();
                    PipelineChoice::Available { raw: generation.raw(), generation }
                })
            }
            StructuredResolve::Ready { pin: None, .. }
            | StructuredResolve::Restoring { .. }
            | StructuredResolve::Terminal { .. } => PipelineChoice::Unavailable,
        }
    }
}

#[allow(dead_code)] // consumed by the native command-list bind integration stage
fn native_exact(generation: NativeGeneration) -> NativePipelineChoice {
    NativePipelineChoice::Exact { raw: generation.raw(), generation }
}

#[allow(dead_code)] // consumed by the native command-list bind integration stage
fn promote_native_choice(
    promoted: &OnceLock<NativeGeneration>, generation: NativeGeneration,
) -> NativePipelineChoice {
    let _ = promoted.set(generation);
    native_exact(promoted.get().expect("initial native exact promotion").clone())
}

#[allow(dead_code)] // consumed by the native command-list bind integration stage
fn finish_native_initial_choice(
    promoted: &OnceLock<NativeGeneration>, pending: &Pending, local: NativePipelineChoice,
) -> NativePipelineChoice {
    if let Some(generation) = promoted.get() {
        return native_exact(generation.clone());
    }
    if pending.build.owners.load(Ordering::Acquire) == 0
        || pending.build.orphan.load(Ordering::Acquire)
    {
        return NativePipelineChoice::Unavailable;
    }
    local
}

pub(super) fn promote_indirect_initial_choice(
    promoted: &OnceLock<NativeGeneration>, generation: NativeGeneration,
) -> IndirectPipelineChoice {
    let _ = promoted.set(generation);
    let generation = promoted.get().expect("initial exact promotion").clone();
    IndirectPipelineChoice::Exact { raw: generation.raw(), generation }
}

pub(super) fn finish_indirect_initial_choice(
    promoted: &OnceLock<NativeGeneration>, pending: &Pending, local: IndirectPipelineChoice,
) -> IndirectPipelineChoice {
    if let Some(generation) = promoted.get() {
        return IndirectPipelineChoice::Exact {
            raw: generation.raw(), generation: generation.clone(),
        };
    }
    if pending.build.owners.load(Ordering::Acquire) == 0
        || pending.build.orphan.load(Ordering::Acquire)
    {
        return IndirectPipelineChoice::Unavailable;
    }
    local
}

pub(super) fn promote_initial_choice(
    promoted: &OnceLock<NativeGeneration>,
    choice: PipelineChoice,
) -> PipelineChoice {
    let PipelineChoice::Available { generation, .. } = choice else {
        return promoted.get().map_or(PipelineChoice::Unavailable, |generation| {
            PipelineChoice::Available { raw: generation.raw(), generation: generation.clone() }
        });
    };
    let _ = promoted.set(generation);
    let generation = promoted.get().expect("an available initial generation was not promoted").clone();
    PipelineChoice::Available { raw: generation.raw(), generation }
}

#[cfg(test)]
struct PipelineResolutionDropProbe(Option<Box<dyn FnOnce() + Send>>);

#[cfg(test)]
impl Drop for PipelineResolutionDropProbe {
    fn drop(&mut self) {
        if let Some(on_drop) = self.0.take() {
            on_drop();
        }
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn pipeline_resolution_for_test(
    original: usize,
    on_drop: impl FnOnce() + Send + 'static,
) -> PipelineResolution {
    pipeline_resolution_for_kind_test(original, false, on_drop)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn pipeline_resolution_for_compute_test(
    original: usize,
    on_drop: impl FnOnce() + Send + 'static,
) -> PipelineResolution {
    pipeline_resolution_for_kind_test(original, true, on_drop)
}

#[cfg(test)]
fn pipeline_resolution_for_kind_test(
    original: usize,
    compute: bool,
    on_drop: impl FnOnce() + Send + 'static,
) -> PipelineResolution {
    let probe = PipelineResolutionDropProbe(Some(Box::new(on_drop)));
    let build = Arc::new(Build::new(Box::new(move || {
        let _keep = &probe;
        0
    }), false));
    let pending = Arc::new(Pending {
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
    });
    PipelineResolution(
        StructuredResolve::initial(original, pending, original, true),
        compute, if compute { UnavailableSet::Omit } else { UnavailableSet::Poison },
    )
}

#[cfg(test)]
impl PipelineResolution {
    pub(in crate::hle::d3d12x) fn identity_for_test(&self) -> (usize, usize) {
        match &self.0 {
            StructuredResolve::Initial { original, pending, .. }
            | StructuredResolve::Deferred { original, pending, .. }
            | StructuredResolve::Restoring { original, pending, .. }
            | StructuredResolve::Terminal { original, pending, .. } => {
                (*original, Arc::as_ptr(pending) as usize)
            }
            StructuredResolve::Ready { original, .. } => (*original, 0),
        }
    }

    pub(in crate::hle::d3d12x) fn unavailable_for_test(&self) -> Self {
        let (original, pending, fallback) = match &self.0 {
            StructuredResolve::Initial { original, pending, fallback, .. }
            | StructuredResolve::Deferred { original, pending, fallback, .. }
            | StructuredResolve::Restoring { original, pending, fallback, .. }
            | StructuredResolve::Terminal { original, pending, fallback, .. } => {
                (*original, pending.clone(), *fallback)
            }
            StructuredResolve::Ready { .. } => panic!("ready resolution cannot be made unavailable"),
        };
        Self(StructuredResolve::Terminal {
            original, pending, fallback,
            failure: StructuredResolveFailure::RestorationUnavailable,
        }, self.1, self.2)
    }
}

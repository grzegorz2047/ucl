//! The states of a decision that a command list keeps for a pipeline, and how one leads to the next.
use super::*;

/// One retained resolver decision. Bind state snapshots it without waiting; a later emission
/// stage can consume it without looking up a possibly reused title address.
#[allow(dead_code)]
#[derive(Clone)]
pub(super) enum StructuredResolve<const R: usize> {
    Ready {
        original: usize,
        pending: Arc<Pending>,
        raw: usize,
        pin: Option<NativeGeneration>,
    },
    Initial {
        original: usize,
        pending: Arc<Pending>,
        fallback: usize,
        bound_unbuilt: bool,
        /// First exact generation successfully consumed from this retained bind. Every clone
        /// shares the winner; unavailable attempts remain retryable.
        promoted: Arc<OnceLock<NativeGeneration>>,
    },
    /// Exact identity retained, but no restoration was requested by this snapshot.
    Deferred {
        original: usize,
        pending: Arc<Pending>,
        fallback: usize,
        restoration: Arc<RestorationDemand<R>>,
    },
    Restoring {
        original: usize,
        pending: Arc<Pending>,
        fallback: usize,
        ticket: RestorationTicket<R>,
    },
    Terminal {
        original: usize,
        pending: Arc<Pending>,
        fallback: usize,
        failure: StructuredResolveFailure,
    },
}

pub(super) const PIPELINE_RESTORATION_EVICTIONS: usize = 2048;
pub(super) const PIPELINE_RESOLUTION_RECEIPTS: usize = 2048;
type PipelineRestorationCoordinator =
    RestorationCoordinator<PIPELINE_RESTORATION_EVICTIONS, PIPELINE_RESOLUTION_RECEIPTS>;

/// Exact restoration identity shared by every clone of one retained bind. Classification only
/// captures the already-installed eviction token; submit/emission demand owns worker startup and
/// the single request publication.
pub(super) struct RestorationDemand<const R: usize> {
    evicted: EvictedBuildToken,
    pub(super) demanded: AtomicBool,
    pub(super) requested: OnceLock<DeferredDemand<R>>,
}

#[derive(Clone)]
pub(super) enum DeferredDemand<const R: usize> {
    Ready(NativeGeneration),
    Restoring(RestorationTicket<R>),
    Failed(StructuredResolveFailure),
}

impl<const R: usize> RestorationDemand<R> {
    pub(super) fn new(evicted: EvictedBuildToken) -> Self {
        Self { evicted, demanded: AtomicBool::new(false), requested: OnceLock::new() }
    }
}

impl RestorationDemand<PIPELINE_RESOLUTION_RECEIPTS> {
    pub(super) fn resident(pending: &Pending) -> Option<NativeGeneration> {
        let recipe = pending.build.recipe.as_ref()?;
        let raw = pending.build.real.load(Ordering::Acquire);
        let (pin, residency) = recipe.pin_with_residency(raw);
        pin.filter(|_| matches!(residency, Residency::Resident | Residency::Rebuilding))
    }

    pub(super) fn request(&self, pending: &Pending) -> DeferredDemand<PIPELINE_RESOLUTION_RECEIPTS> {
        self.demanded.store(true, Ordering::Release);
        if let Some(pin) = Self::resident(pending) {
            return DeferredDemand::Ready(pin);
        }
        let requested = self.requested.get_or_init(|| {
            let _demand = crate::stall::span(crate::stall::StallKind::PipelineRestoreDemand);
            if let Some(pin) = Self::resident(pending) {
                return DeferredDemand::Ready(pin);
            }
            // Retire terminal attempts left by abandoned lists before consuming another bounded
            // slot. A failed ticket is terminal for this retained bind; a later bind gets a new
            // demand cell and may retry the still-exact eviction token.
            reconcile_pipeline_restorations();
            let requested = pipeline_restoration_coordinator().request_foreground(&self.evicted);
            // Publication/reconciliation can cross the exact-token snapshot and request. Prefer
            // the retained build's newly owned resident generation over a stale refusal.
            if let Some(pin) = Self::resident(pending) {
                return DeferredDemand::Ready(pin);
            }
            requested.map_or(
                DeferredDemand::Failed(StructuredResolveFailure::RestorationUnavailable),
                DeferredDemand::Restoring,
            )
        }).clone();
        // A failed attempt is terminal only for this demand cell. Another retained bind may
        // retry the same exact eviction and publish its replacement before this bind emits.
        Self::resident(pending).map_or(requested, DeferredDemand::Ready)
    }
}

/// Merely obtaining the coordinator neither starts workers nor enables eviction.
pub(super) fn pipeline_restoration_coordinator() -> &'static PipelineRestorationCoordinator {
    static COORDINATOR: OnceLock<PipelineRestorationCoordinator> = OnceLock::new();
    COORDINATOR.get_or_init(|| {
        PipelineRestorationCoordinator::new_with_pressure_stats(1, Some(pressure_counters()))
            .expect("nonzero pipeline restoration capacities")
    })
}

pub(super) fn reconcile_pipeline_restorations() {
    let _reconcile = crate::stall::span(crate::stall::StallKind::PipelineRestoreReconcile);
    let _ = pipeline_restoration_coordinator().reconcile(PIPELINE_RESOLUTION_RECEIPTS);
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum StructuredResolveFailure {
    MissingEvictionRecord,
    RestorationUnavailable,
    Refused,
    Cancelled,
    Panicked,
    BuildFailed,
    Released,
}

#[allow(dead_code)]
pub(super) struct StructuredResolvedPipeline {
    pub(super) raw: usize,
    pub(super) pin: Option<NativeGeneration>,
    pub(super) bound_unbuilt: bool,
}

#[allow(dead_code)]
impl<const R: usize> StructuredResolve<R> {
    pub(super) fn initial(original: usize, pending: Arc<Pending>, fallback: usize, bound_unbuilt: bool) -> Self {
        Self::Initial {
            original,
            pending,
            fallback,
            bound_unbuilt,
            promoted: Arc::new(OnceLock::new()),
        }
    }

    /// Never waits. An unpromoted initial build or restoration returns only its retained fallback.
    pub(super) fn nonblocking(&self) -> StructuredResolvedPipeline {
        match self {
            Self::Ready { raw, pin, .. } => StructuredResolvedPipeline {
                raw: *raw, pin: pin.clone(), bound_unbuilt: false,
            },
            Self::Initial { fallback, bound_unbuilt, promoted, .. } => match promoted.get() {
                Some(generation) => StructuredResolvedPipeline {
                    raw: generation.raw(), pin: Some(generation.clone()), bound_unbuilt: false,
                },
                None => StructuredResolvedPipeline {
                    raw: *fallback, pin: None, bound_unbuilt: *bound_unbuilt,
                },
            },
            Self::Deferred { fallback, .. } | Self::Restoring { fallback, .. }
            | Self::Terminal { fallback, .. } => {
                StructuredResolvedPipeline { raw: *fallback, pin: None, bound_unbuilt: true }
            }
        }
    }

    /// Wait only for an already-classified exact restoration. A successfully promoted initial
    /// choice is already exact; other initial cold-build policy remains with the existing resolver.
    pub(super) fn wait_exact(&self) -> Result<Option<StructuredResolvedPipeline>, StructuredResolveFailure> {
        match self {
            Self::Ready { raw, pin, .. } => Ok(Some(StructuredResolvedPipeline {
                raw: *raw, pin: pin.clone(), bound_unbuilt: false,
            })),
            Self::Initial { promoted, .. } => Ok(promoted.get().map(|generation| StructuredResolvedPipeline {
                raw: generation.raw(), pin: Some(generation.clone()), bound_unbuilt: false,
            })),
            Self::Deferred { .. } => Ok(None),
            Self::Restoring { pending, ticket, .. } => ticket.wait_and_take_pin_for(Some(pending))
                .map(|pin| Some(StructuredResolvedPipeline { raw: pin.raw(), pin: Some(pin), bound_unbuilt: false }))
                .map_err(StructuredResolveFailure::from),
            Self::Terminal { failure, .. } => Err(*failure),
        }
    }
}

impl From<RehydrateCompletion> for StructuredResolveFailure {
    fn from(completion: RehydrateCompletion) -> Self {
        match completion {
            RehydrateCompletion::Refused => Self::Refused,
            RehydrateCompletion::Cancelled => Self::Cancelled,
            RehydrateCompletion::Panicked => Self::Panicked,
            RehydrateCompletion::BuildFailed => Self::BuildFailed,
            RehydrateCompletion::Released => Self::Released,
            RehydrateCompletion::Reserved | RehydrateCompletion::Queued
            | RehydrateCompletion::Succeeded { .. } => Self::RestorationUnavailable,
        }
    }
}

/// Retain one point-in-time bind decision. This takes no coordinator receipt, starts no worker,
/// and submits no work. An absent generation keeps only its exact installed eviction identity.
pub(super) fn classify_retained<const R: usize>(original: usize, pending: &Arc<Pending>) -> StructuredResolve<R> {
    let fallback = pending.stand(original);
    if !pending.build.completed.load(Ordering::Acquire) {
        return StructuredResolve::initial(original, pending.clone(), fallback, true);
    }
    let done = pending.build.done.lock().unwrap();
    let raw = pending.build.real.load(Ordering::Acquire);
    if !*done {
        return StructuredResolve::initial(original, pending.clone(), fallback, true);
    }
    let Some(recipe) = pending.build.recipe.as_ref() else {
        return match pending.build.pin_one_shot(raw) {
            Some(pin) => StructuredResolve::Ready {
                original, pending: pending.clone(), raw, pin: Some(pin),
            },
            None => StructuredResolve::initial(original, pending.clone(), fallback, false),
        };
    };
    let (pin, residency) = recipe.pin_with_residency(raw);
    match (pin, residency) {
        (Some(pin), Residency::Resident | Residency::Rebuilding) => {
            StructuredResolve::Ready {
                original, pending: pending.clone(), raw, pin: Some(pin),
            }
        }
        (_, Residency::Failed) => match pending.build.eviction_token() {
            Some(evicted) => StructuredResolve::Deferred {
                original, pending: pending.clone(), fallback,
                restoration: Arc::new(RestorationDemand::new(evicted)),
            },
            None => StructuredResolve::initial(original, pending.clone(), fallback, false),
        },
        _ => match pending.build.eviction_token() {
            Some(evicted) => StructuredResolve::Deferred {
                original, pending: pending.clone(), fallback,
                restoration: Arc::new(RestorationDemand::new(evicted)),
            },
            None => StructuredResolve::Terminal {
                original, pending: pending.clone(), fallback,
                failure: StructuredResolveFailure::MissingEvictionRecord,
            },
        },
    }
}

/// Classify one retained Pending without running driver work or waiting. The caller supplies the
/// private coordinator and queue so this foundation neither creates a live policy singleton nor
/// starts workers. No Build, recipe, registry, coordinator, or queue lock overlaps submission.
#[allow(dead_code)]
pub(super) fn classify_structured_on<const E: usize, const R: usize>(
    original: usize,
    pending: &Arc<Pending>,
    coordinator: &RestorationCoordinator<E, R>,
    q: &BuildQueue,
) -> StructuredResolve<R> {
    enum Snapshot {
        Ready(usize, Option<NativeGeneration>),
        Initial(usize, bool),
        Failed(usize),
        Restore(usize),
    }
    let snapshot = || {
        let fallback = pending.stand(original);
        if !pending.build.completed.load(Ordering::Acquire) {
            return Snapshot::Initial(fallback, true);
        }
        let done = pending.build.done.lock().unwrap();
        let raw = pending.build.real.load(Ordering::Acquire);
        if !*done {
            return Snapshot::Initial(fallback, true);
        }
        let Some(recipe) = pending.build.recipe.as_ref() else {
            return match pending.build.pin_one_shot(raw) {
                Some(pin) => Snapshot::Ready(raw, Some(pin)),
                None => Snapshot::Initial(fallback, false),
            };
        };
        let (pin, residency) = recipe.pin_with_residency(raw);
        match (pin, residency) {
            // A speculative replacement may mark the recipe Rebuilding while the old exact
            // resident generation remains published and fully usable.
            (Some(pin), Residency::Resident | Residency::Rebuilding) => Snapshot::Ready(raw, Some(pin)),
            (None, Residency::Evicted | Residency::Rebuilding) => Snapshot::Restore(fallback),
            (None, Residency::Failed) => Snapshot::Failed(fallback),
            _ => Snapshot::Restore(fallback),
        }
    };
    let fallback = match snapshot() {
        Snapshot::Ready(raw, pin) => return StructuredResolve::Ready {
            original, pending: pending.clone(), raw, pin,
        },
        Snapshot::Initial(fallback, bound_unbuilt) => {
            return StructuredResolve::initial(original, pending.clone(), fallback, bound_unbuilt);
        }
        Snapshot::Failed(fallback) if pending.build.eviction_token().is_none() => {
            return StructuredResolve::initial(original, pending.clone(), fallback, false);
        }
        Snapshot::Failed(fallback) => fallback,
        Snapshot::Restore(fallback) => fallback,
    };
    let Some(evicted) = pending.build.eviction_token() else {
        // Terminal reconciliation clears the token after publication. Reclassify once so that
        // race returns the new exact resident pin instead of a false missing-record failure.
        return match snapshot() {
            Snapshot::Ready(raw, pin) => StructuredResolve::Ready {
                original, pending: pending.clone(), raw, pin,
            },
            Snapshot::Initial(fallback, bound_unbuilt) => {
                StructuredResolve::initial(original, pending.clone(), fallback, bound_unbuilt)
            }
            Snapshot::Failed(fallback) => {
                StructuredResolve::initial(original, pending.clone(), fallback, false)
            }
            Snapshot::Restore(fallback) => StructuredResolve::Terminal {
                original, pending: pending.clone(), fallback,
                failure: StructuredResolveFailure::MissingEvictionRecord,
            },
        };
    };
    #[cfg(test)]
    let before_request = coordinator.before_classified_request.lock().unwrap().take();
    #[cfg(test)]
    if let Some(before_request) = before_request {
        before_request();
    }
    let requested = coordinator.request_exact_on(&evicted, RehydratePriority::Foreground, q);
    // Success may publish and reconcile after the token snapshot but before this request. Its
    // exact current pin wins over the stale request's Cancelled terminal state.
    if let Snapshot::Ready(raw, pin) = snapshot() {
        return StructuredResolve::Ready {
            original, pending: pending.clone(), raw, pin,
        };
    }
    match requested {
        Some(ticket) => StructuredResolve::Restoring {
            original, pending: pending.clone(), fallback, ticket,
        },
        None => StructuredResolve::Terminal {
            original, pending: pending.clone(), fallback,
            failure: StructuredResolveFailure::RestorationUnavailable,
        },
    }
}

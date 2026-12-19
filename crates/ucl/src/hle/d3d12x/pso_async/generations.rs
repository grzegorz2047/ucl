//! The native pipelines a build has had one after another, and how long each of them lives.
use super::*;

pub(super) struct Generation<T> {
    pub(super) id: u64,
    pub(super) raw: usize,
    pub(super) _owner: T,
    // Declared after `_owner`: its drop records only after that generation owner's COM Release.
    pub(super) pressure_release: GenerationPressureRelease,
}

#[derive(Default)]
pub(super) struct GenerationPressureRelease(OnceLock<Arc<PipelinePressureCounters>>);

impl GenerationPressureRelease {
    pub(super) fn arm(&self, counters: Arc<PipelinePressureCounters>) { let _ = self.0.set(counters); }
}

impl Drop for GenerationPressureRelease {
    fn drop(&mut self) {
        if let Some(counters) = self.0.get() {
            counters.generation_owners_released.fetch_add(1, Ordering::Relaxed);
        }
    }
}

pub(super) struct GenerationSlot<T> {
    pub(super) next: u64,
    pub(super) resident: Option<Arc<Generation<T>>>,
    pub(super) residency: Residency,
}

impl<T> Default for GenerationSlot<T> {
    fn default() -> Self { Self { next: 0, resident: None, residency: Residency::Rebuilding } }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Residency {
    Resident,
    Evicted,
    Rebuilding,
    Failed,
}

impl<T> GenerationSlot<T> {
    pub(super) fn publish(&mut self, raw: usize, owner: T) -> (Arc<Generation<T>>, Option<Arc<Generation<T>>>) {
        self.next = self.next.checked_add(1).expect("pipeline generation id exhausted");
        let generation = Arc::new(Generation {
            id: self.next, raw, _owner: owner, pressure_release: Default::default(),
        });
        let replaced = self.resident.replace(generation.clone());
        self.residency = Residency::Resident;
        (generation, replaced)
    }

    pub(super) fn pin(&self, raw: usize) -> Option<Arc<Generation<T>>> {
        self.resident.as_ref().filter(|generation| generation.raw == raw).cloned()
    }

    pub(super) fn mark_rebuilding(&mut self) -> Residency {
        let previous = self.residency;
        self.residency = Residency::Rebuilding;
        previous
    }

    pub(super) fn finish_rebuild(&mut self, result: RebuildResult, previous: Option<Residency>) {
        self.residency = if self.resident.is_some() {
            Residency::Resident
        } else {
            match result {
                RebuildResult::Failed => Residency::Failed,
                RebuildResult::Abandoned | RebuildResult::NotReady => match previous {
                    Some(Residency::Evicted) => Residency::Evicted,
                    Some(Residency::Failed) => Residency::Failed,
                    _ => Residency::Failed,
                },
                RebuildResult::Published { .. } => Residency::Failed,
            }
        };
    }

    pub(super) fn detach(&mut self, raw: usize) -> Option<Arc<Generation<T>>> {
        if self.residency != Residency::Resident || self.resident.as_ref()?.raw != raw {
            return None;
        }
        self.residency = Residency::Evicted;
        self.resident.take()
    }
}

/// One immutable native pipeline generation. Its strong owner keeps the exact object alive even
/// after the title releases its stand-in or a later rebuild publishes the same raw address.
#[derive(Clone)]
pub(in crate::hle::d3d12x) struct NativeGeneration {
    pub(super) generation: Arc<Generation<ID3D12PipelineState>>,
    pub(super) recipe: Weak<RecipeInner>,
}

impl NativeGeneration {
    #[allow(dead_code)] // consumed by the later retirement diagnostics stage
    pub(in crate::hle::d3d12x) fn id(&self) -> u64 { self.generation.id }
    #[allow(dead_code)] // exposed to focused generation-capture tests
    pub(in crate::hle::d3d12x) fn raw(&self) -> usize { self.generation.raw }
    pub(in crate::hle::d3d12x) fn same(&self, other: &Self) -> bool { Arc::ptr_eq(&self.generation, &other.generation) }
    // The owner allocation, rather than `raw`, distinguishes ABA reuse by a later generation.
    pub(in crate::hle::d3d12x) fn identity(&self) -> usize { Arc::as_ptr(&self.generation) as usize }
    #[allow(dead_code)]
    pub(super) fn ledger_identity(&self) -> LedgerNativeGeneration {
        LedgerNativeGeneration { id: self.id(), identity: self.identity() }
    }
}

impl Build {
    /// Pin a completed one-shot result while the caller holds `done`. The extra COM owner and
    /// allocation are paid only when a retained bind snapshot first selects the pipeline.
    pub(super) fn pin_one_shot(&self, raw: usize) -> Option<NativeGeneration> {
        if raw == 0 || self.recipe.is_some() {
            return None;
        }
        let mut cached = self.one_shot_generation.lock().unwrap();
        let generation = match cached.as_ref() {
            Some(generation) if generation.raw == raw => generation.clone(),
            Some(_) => return None,
            None => {
                let p = raw as *mut std::ffi::c_void;
                let owner = unsafe { ID3D12PipelineState::from_raw_borrowed(&p) }?.clone();
                let generation = Arc::new(Generation {
                    id: 1, raw, _owner: owner, pressure_release: Default::default(),
                });
                *cached = Some(generation.clone());
                generation
            }
        };
        Some(NativeGeneration { generation, recipe: Weak::new() })
    }
}

pub(super) struct GenerationRetirements<G, R> {
    pub(super) pending: Vec<(R, Vec<G>)>,
    pub(super) poisoned: Vec<G>,
    poisoned_identities: Option<HashSet<usize>>,
}

impl<G, R> GenerationRetirements<G, R> {
    pub(super) const fn new() -> Self {
        Self { pending: Vec::new(), poisoned: Vec::new(), poisoned_identities: None }
    }

    pub(super) fn sweep(&mut self, complete: impl Fn(&R) -> bool) -> Vec<(R, Vec<G>)> {
        let mut retired = Vec::new();
        let mut i = 0;
        while i < self.pending.len() {
            if complete(&self.pending[i].0) {
                retired.push(self.pending.swap_remove(i));
            } else {
                i += 1;
            }
        }
        retired
    }

    pub(super) fn push(&mut self, receipt: R, pins: Vec<G>) {
        if !pins.is_empty() {
            self.pending.push((receipt, pins));
        }
    }

    /// Retain new identities permanently and return duplicates for destruction by the caller.
    pub(super) fn poison(&mut self, pins: Vec<G>, identity: impl Fn(&G) -> usize) -> Vec<G> {
        let identities = self.poisoned_identities.get_or_insert_with(HashSet::new);
        let mut duplicates = Vec::new();
        for pin in pins {
            if identities.insert(identity(&pin)) {
                self.poisoned.push(pin);
            } else {
                duplicates.push(pin);
            }
        }
        duplicates
    }
}

/// Snapshot one receipt per exact fence owner, observe those owners without the state mutex, then
/// retire every batch proven complete by that monotonic observation. Receipts appended during the
/// probes are eligible only when they use an owner present in the snapshot.
pub(super) fn sweep_retirements<G, R, K, V>(
    state: &Mutex<GenerationRetirements<G, R>>,
    key: impl Fn(&R) -> K,
    observe: impl Fn(&R) -> V,
    complete: impl Fn(&R, &HashMap<K, V>) -> bool,
) where
    R: Clone,
    K: Eq + std::hash::Hash,
{
    let probes = {
        let retiring = state.lock().unwrap();
        let mut probes = HashMap::new();
        for (receipt, _) in &retiring.pending {
            probes.entry(key(receipt)).or_insert_with(|| receipt.clone());
        }
        probes
    };
    let observed = probes.into_iter().map(|(key, receipt)| (key, observe(&receipt))).collect();
    let retired = {
        let mut retiring = state.lock().unwrap();
        retiring.sweep(|receipt| complete(receipt, &observed))
    };
    drop(retired);
}

pub(super) fn dedup_generations<G>(pins: impl Iterator<Item = G>, identity: impl Fn(&G) -> usize) -> Vec<G> {
    let mut unique = Vec::new();
    let mut identities = HashSet::new();
    for pin in pins {
        if identities.insert(identity(&pin)) {
            unique.push(pin);
        }
    }
    unique
}

static RETIRING_GENERATIONS: Mutex<GenerationRetirements<NativeGeneration, super::super::alloc_pool::SubmissionReceipt>> =
    Mutex::new(GenerationRetirements::new());

pub(super) fn sweep_native_generations() {
    sweep_retirements(
        &RETIRING_GENERATIONS,
        super::super::alloc_pool::SubmissionReceipt::fence_identity,
        super::super::alloc_pool::SubmissionReceipt::completed_value,
        |receipt, observed| {
            observed
                .get(&receipt.fence_identity())
                .is_some_and(|&completed| completed >= receipt.target_value())
        },
    );
}

/// Keep the exact native generations used by one executed title submission until its strong
/// queue receipt completes. Completed batches are swept whenever another pinned batch arrives.
pub(in crate::hle::d3d12x) fn retire_native_generations<'a>(
    receipt: super::super::alloc_pool::SubmissionReceipt,
    pins: impl Iterator<Item = &'a NativeGeneration>,
) {
    if receipt.is_complete() {
        return;
    }
    let pins = dedup_generations(pins.cloned(), NativeGeneration::identity);
    if pins.is_empty() {
        return;
    }
    RETIRING_GENERATIONS.lock().unwrap().push(receipt, pins);
    sweep_native_generations();
}

/// Native execution began but no exact retirement marker could be recorded. Retain every exact
/// generation permanently: dropping any of them could free a pipeline still referenced by GPU work.
pub(in crate::hle::d3d12x) fn poison_native_generations<'a>(pins: impl Iterator<Item = &'a NativeGeneration>) {
    let pins = dedup_generations(pins.cloned(), NativeGeneration::identity);
    if pins.is_empty() {
        return;
    }
    sweep_native_generations();
    let mut retiring = RETIRING_GENERATIONS.lock().unwrap();
    let duplicates = retiring.poison(pins, NativeGeneration::identity);
    drop(retiring);
    drop(duplicates);
}

/// Poll completed submission receipts in tests that have no subsequent submission.
pub fn sweep_native_generations_for_test() {
    sweep_native_generations();
}

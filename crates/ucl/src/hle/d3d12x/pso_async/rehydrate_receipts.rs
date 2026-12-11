//! Receipts for evicted pipelines that are to be built again: what was asked, and how it ended.
use super::*;

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RehydratePriority { Background, Foreground }

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RehydrateRequestReceipt { Refused, Queued { priority: RehydratePriority } }

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RehydrateCompletion { Reserved, Refused, Queued, Cancelled, Panicked, BuildFailed, Released,
    Succeeded { replacement: LedgerNativeGeneration } }

impl RehydrateCompletion {
    pub(super) fn terminal(self) -> bool { !matches!(self, Self::Reserved | Self::Queued) }
}

#[allow(dead_code)]
#[derive(Clone)]
pub(super) struct RehydrateAttemptToken { registry_instance: u64, slot: usize, slot_generation: u64,
    serial: u64, pub(super) attempt_generation: u64, pub(super) evicted: EvictedBuildToken }

pub(super) mod rehydrate_success {
    use super::*;
    enum Authority { Current, Published }
    pub(in crate::hle::d3d12x::pso_async) struct Proof { attempt: RehydrateAttemptToken, build: Weak<Build>, recipe: Recipe,
        replacement: NativeGeneration, authority: Authority }
    impl Proof {
        pub(in crate::hle::d3d12x::pso_async) fn new(attempt: &RehydrateAttemptToken, build: &Arc<Build>,
            replacement: &NativeGeneration) -> Option<Self> {
            if !Weak::ptr_eq(&attempt.evicted.build, &Arc::downgrade(build)) { return None }
            let recipe = build.recipe.as_ref()?;
            let (current, residency) = recipe.pin_with_residency(build.real.load(Ordering::Acquire));
            (residency == Residency::Resident && current.as_ref().is_some_and(|current| current.same(replacement))).then(||
                Self { attempt: attempt.clone(), build: Arc::downgrade(build), recipe: recipe.clone(),
                    replacement: replacement.clone(), authority: Authority::Current })
        }
        pub(in crate::hle::d3d12x::pso_async) fn published(attempt: &RehydrateAttemptToken, build: &Build, recipe: &Recipe,
            replacement: &NativeGeneration) -> Option<Self> {
            if attempt.evicted.build.as_ptr() != build as *const Build
                || !Weak::ptr_eq(&replacement.recipe, &Arc::downgrade(&recipe.0))
                || build.recipe.as_ref().is_none_or(|owned| !Arc::ptr_eq(&owned.0, &recipe.0)) { return None }
            let (current, residency) = recipe.pin_with_residency(replacement.raw());
            if residency != Residency::Resident || current.as_ref().is_none_or(|current| !current.same(replacement)) { return None }
            Some(Self { attempt: attempt.clone(), build: attempt.evicted.build.clone(), recipe: recipe.clone(),
                replacement: replacement.clone(), authority: Authority::Published })
        }
        pub(in crate::hle::d3d12x::pso_async) fn valid_locked(&self, attempt: &RehydrateAttemptToken, build: &Arc<Build>) -> bool {
            if !self.attempt.exact(attempt) { return false }
            if !Weak::ptr_eq(&self.build, &Arc::downgrade(build)) { return false }
            let Some(recipe) = build.recipe.as_ref() else { return false };
            Arc::ptr_eq(&recipe.0, &self.recipe.0) && match self.authority {
                Authority::Current => recipe.0.resident_generation.load(Ordering::Acquire) == self.replacement.id(),
                Authority::Published => Weak::ptr_eq(&self.replacement.recipe, &Arc::downgrade(&recipe.0)),
            }
        }

        pub(in crate::hle::d3d12x::pso_async) fn replacement(&self) -> LedgerNativeGeneration { self.replacement.ledger_identity() }
        pub(in crate::hle::d3d12x::pso_async) fn pin(&self) -> NativeGeneration { self.replacement.clone() }
    }
}

impl RehydrateAttemptToken {
    pub(super) fn exact(&self, other: &Self) -> bool {
        self.registry_instance == other.registry_instance
            && self.slot == other.slot
            && self.slot_generation == other.slot_generation
            && self.serial == other.serial
            && self.attempt_generation == other.attempt_generation
            && self.evicted.exact(&other.evicted)
    }
}

struct RehydrateReceiptEntry { token: RehydrateAttemptToken, state: RehydrateCompletion, priority: RehydratePriority }
pub(super) struct RehydrateReceiptSlot { pub(super) generation: u64, entry: Option<RehydrateReceiptEntry> }
pub(super) struct RehydrateReceiptInner { pub(super) serial: u64, pub(super) exhausted: bool, pub(super) slots: Box<[RehydrateReceiptSlot]> }

/// Bounded truth about asynchronous rehydration attempts. Queue submission and pipeline building
/// happen outside this lock; accepting a queue request records only Queued, never success.
#[allow(dead_code)]
pub(super) struct RehydrateReceiptRegistry<const N: usize> { instance: u64, pub(super) inner: Mutex<RehydrateReceiptInner> }

#[allow(dead_code)]
#[derive(Clone)]
pub(super) struct RehydrateReceiptRecord { pub(super) token: RehydrateAttemptToken, pub(super) state: RehydrateCompletion, pub(super) priority: RehydratePriority }

static NEXT_REHYDRATE_RECEIPT_INSTANCE: AtomicU64 = AtomicU64::new(1);

#[allow(dead_code)]
impl<const N: usize> RehydrateReceiptRegistry<N> {
    pub(super) fn new() -> Option<Self> {
        if N == 0 { return None }
        let instance = allocate_evicted_ledger_instance(&NEXT_REHYDRATE_RECEIPT_INSTANCE)?;
        Some(Self { instance, inner: Mutex::new(RehydrateReceiptInner { serial: 0, exhausted: false,
            slots: (0..N).map(|_| RehydrateReceiptSlot { generation: 0, entry: None })
                .collect::<Vec<_>>().into_boxed_slice() }) })
    }

    pub(super) fn reserve<'a>(&'a self, evicted: &EvictedBuildToken) -> Option<RehydrateReceiptReservation<'a, N>> {
        let mut inner = self.inner.lock().unwrap();
        self.reserve_locked(&mut inner, evicted)
    }

    pub(super) fn reserve_unique<'a>(
        &'a self, evicted: &EvictedBuildToken, allow_new: bool,
    ) -> Result<Option<RehydrateReceiptReservation<'a, N>>, RehydrateReceiptRecord> {
        let mut inner = self.inner.lock().unwrap();
        if let Some(entry) = inner.slots.iter().filter_map(|slot| slot.entry.as_ref())
            .find(|entry| entry.token.evicted.exact(evicted)) {
            return Err(RehydrateReceiptRecord {
                token: entry.token.clone(), state: entry.state, priority: entry.priority,
            });
        }
        if !allow_new { return Ok(None) }
        Ok(self.reserve_locked(&mut inner, evicted))
    }

    fn reserve_locked<'a>(
        &'a self, inner: &mut RehydrateReceiptInner, evicted: &EvictedBuildToken,
    ) -> Option<RehydrateReceiptReservation<'a, N>> {
        if inner.exhausted { return None }
        let slot = inner.slots.iter().position(|slot| slot.entry.is_none())?;
        let Some(serial) = inner.serial.checked_add(1) else {
            inner.exhausted = true;
            return None;
        };
        let Some(slot_generation) = inner.slots[slot].generation.checked_add(1) else {
            inner.exhausted = true;
            return None;
        };
        let token = RehydrateAttemptToken { registry_instance: self.instance, slot, slot_generation,
            serial, attempt_generation: serial, evicted: evicted.clone() };
        inner.serial = serial;
        inner.slots[slot].generation = slot_generation;
        inner.slots[slot].entry = Some(RehydrateReceiptEntry {
            token: token.clone(), state: RehydrateCompletion::Reserved, priority: RehydratePriority::Background,
        });
        Some(RehydrateReceiptReservation { registry: self, token, submitted: false })
    }

    pub(super) fn publish(&self, token: &RehydrateAttemptToken, state: RehydrateCompletion) -> bool {
        self.publish_checked(token, state)
    }

    fn publish_checked(&self, token: &RehydrateAttemptToken, mut state: RehydrateCompletion) -> bool {
        if !state.terminal() || matches!(state, RehydrateCompletion::Succeeded { .. }) { return false }
        let live_build = token.evicted.build.upgrade();
        if live_build.is_none() { state = RehydrateCompletion::Released }
        let mut inner = self.inner.lock().unwrap();
        let Some(entry) = inner.slots.get_mut(token.slot).and_then(|slot| slot.entry.as_mut()) else { return false };
        if !entry.token.exact(token) { return false }
        let allowed = match state {
            RehydrateCompletion::Refused => matches!(entry.state, RehydrateCompletion::Reserved | RehydrateCompletion::Queued),
            RehydrateCompletion::Released => matches!(entry.state, RehydrateCompletion::Reserved | RehydrateCompletion::Queued),
            RehydrateCompletion::Cancelled | RehydrateCompletion::Panicked
            | RehydrateCompletion::BuildFailed => entry.state == RehydrateCompletion::Queued,
            RehydrateCompletion::Succeeded { replacement } => entry.state == RehydrateCompletion::Queued
                && replacement != entry.token.evicted.native,
            _ => false,
        };
        if !allowed { return false }
        entry.state = state;
        true
    }

    pub(super) fn publish_success(&self, token: &RehydrateAttemptToken, proof: &rehydrate_success::Proof) -> bool {
        let Some(build) = token.evicted.build.upgrade() else {
            return self.publish(token, RehydrateCompletion::Released);
        };
        let done = build.done.lock().unwrap();
        if build.owners.load(Ordering::Acquire) == 0 || build.orphan.load(Ordering::Acquire) {
            drop(done);
            return self.publish(token, RehydrateCompletion::Released);
        }
        if !proof.valid_locked(token, &build) {
            return false;
        }
        let mut inner = self.inner.lock().unwrap();
        let Some(entry) = inner.slots.get_mut(token.slot).and_then(|slot| slot.entry.as_mut()) else { return false };
        let replacement = proof.replacement();
        if entry.state != RehydrateCompletion::Queued || !entry.token.exact(token)
            || replacement == entry.token.evicted.native { return false }
        entry.state = RehydrateCompletion::Succeeded { replacement }; true
    }

    fn accept(&self, token: &RehydrateAttemptToken, priority: RehydratePriority) -> bool {
        let mut inner = self.inner.lock().unwrap();
        let Some(entry) = inner.slots.get_mut(token.slot).and_then(|slot| slot.entry.as_mut()) else { return false };
        if entry.state != RehydrateCompletion::Reserved || !entry.token.exact(token) { return false }
        entry.state = RehydrateCompletion::Queued; entry.priority = priority; true
    }

    pub(super) fn promote(&self, token: &RehydrateAttemptToken) -> bool {
        let mut inner = self.inner.lock().unwrap();
        let Some(entry) = inner.slots.get_mut(token.slot).and_then(|slot| slot.entry.as_mut()) else { return false };
        if entry.state != RehydrateCompletion::Queued || !entry.token.exact(token) { return false }
        entry.priority = RehydratePriority::Foreground; true
    }

    pub(super) fn records(&self, limit: usize) -> Vec<RehydrateReceiptRecord> {
        let mut inner = self.inner.lock().unwrap();
        let mut records = Vec::new();
        for slot in &mut inner.slots {
            let Some(entry) = slot.entry.as_mut() else { continue };
            if !entry.state.terminal() && entry.token.evicted.build.strong_count() == 0 {
                entry.state = RehydrateCompletion::Released;
            }
            if records.len() == limit { break }
            records.push(RehydrateReceiptRecord {
                token: entry.token.clone(), state: entry.state, priority: entry.priority,
            });
        }
        records
    }

    pub(super) fn retire(&self, token: &RehydrateAttemptToken) -> bool {
        let mut inner = self.inner.lock().unwrap();
        let Some(slot) = inner.slots.get_mut(token.slot) else { return false };
        if slot.entry.as_ref().is_none_or(|entry| !entry.state.terminal() || !entry.token.exact(token)) {
            return false;
        }
        slot.entry = None;
        true
    }
}

#[allow(dead_code)]
pub(super) struct RehydrateReceiptReservation<'a, const N: usize> { registry: &'a RehydrateReceiptRegistry<N>,
    pub(super) token: RehydrateAttemptToken, submitted: bool }

#[allow(dead_code)]
impl<'a, const N: usize> RehydrateReceiptReservation<'a, N> {
    pub(super) fn refused(mut self) -> Option<(RehydrateRequestReceipt, RehydrateAttemptToken)> {
        self.submitted = self.registry.publish(&self.token, RehydrateCompletion::Refused);
        self.submitted.then(|| (RehydrateRequestReceipt::Refused, self.token.clone()))
    }

    pub(super) fn accepted(mut self, priority: RehydratePriority) -> Option<(RehydrateRequestReceipt, RehydrateQueuedReceipt<'a, N>)> {
        if !self.registry.accept(&self.token, priority) {
            return None;
        }
        self.submitted = true;
        let token = self.token.clone();
        Some((RehydrateRequestReceipt::Queued { priority }, RehydrateQueuedReceipt {
            registry: self.registry, token, completed: false,
        }))
    }

    pub(super) fn accepted_token(mut self, priority: RehydratePriority) -> Option<RehydrateAttemptToken> {
        if !self.registry.accept(&self.token, priority) { return None }
        self.submitted = true;
        Some(self.token.clone())
    }
}

impl<const N: usize> Drop for RehydrateReceiptReservation<'_, N> {
    fn drop(&mut self) {
        if !self.submitted {
            let mut inner = self.registry.inner.lock().unwrap();
            if let Some(slot) = inner.slots.get_mut(self.token.slot) {
                if slot.entry.as_ref().is_some_and(|entry| {
                    entry.state == RehydrateCompletion::Reserved && entry.token.exact(&self.token)
                }) {
                    slot.entry = None;
                }
            }
        }
    }
}

#[allow(dead_code)]
pub(super) struct RehydrateQueuedReceipt<'a, const N: usize> { registry: &'a RehydrateReceiptRegistry<N>,
    pub(super) token: RehydrateAttemptToken, completed: bool }

#[allow(dead_code)]
impl<const N: usize> RehydrateQueuedReceipt<'_, N> {
    pub(super) fn replacement(&self, build: &Arc<Build>, replacement: &NativeGeneration) -> Option<rehydrate_success::Proof> {
        rehydrate_success::Proof::new(&self.token, build, replacement)
    }

    pub(super) fn complete(mut self, completion: RehydrateCompletion) -> bool {
        self.completed = self.registry.publish(&self.token, completion);
        self.completed
    }

    pub(super) fn complete_success(mut self, proof: rehydrate_success::Proof) -> bool {
        self.completed = self.registry.publish_success(&self.token, &proof);
        self.completed
    }
}

impl<const N: usize> Drop for RehydrateQueuedReceipt<'_, N> {
    fn drop(&mut self) {
        if !self.completed {
            let completion = if std::thread::panicking() {
                RehydrateCompletion::Panicked
            } else {
                RehydrateCompletion::Cancelled
            };
            let _ = self.registry.publish(&self.token, completion);
        }
    }
}

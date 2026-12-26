//! Shared view-heap epochs and tracked SRV descriptor identities.

use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::hle::d3d12x) struct SharedViewEpoch(pub(super) u64);

pub(super) enum EpochRetirement<R> {
    Reserved,
    Receipt(R, std::time::Instant),
    Poisoned,
}

pub(super) struct SharedViewEpochs<R> {
    pub(super) next: u64,
    pub(super) poisoned: bool,
    pub(super) pending: Vec<(SharedViewEpoch, EpochRetirement<R>)>,
    /// Active count of bounded quiescent-drain waiters pausing new `reserve()` calls so
    /// continuous multi-thread pipelining cannot starve SRV rewrites indefinitely.
    pub(super) draining: usize,
    /// Active count of waiters blocked on `SHARED_VIEW_EPOCHS_CV` for a `Reserved` epoch to
    /// attach, cancel, or poison.
    pub(super) reserved_waiters: usize,
    /// Smoothed completion latency (ms) of recently retired shared-view epoch receipts (`rev#4223`).
    pub(super) latency_ema_ms: Option<u64>,
}

impl<R> SharedViewEpochs<R> {
    pub(super) const fn new() -> Self {
        Self {
            next: 0,
            poisoned: false,
            pending: Vec::new(),
            draining: 0,
            reserved_waiters: 0,
            latency_ema_ms: None,
        }
    }

    pub(super) fn reserve(&mut self) -> SharedViewEpoch {
        self.next = self.next.checked_add(1).expect("shared view heap epoch overflow");
        let epoch = SharedViewEpoch(self.next);
        self.pending.push((epoch, EpochRetirement::Reserved));
        epoch
    }

    pub(super) fn cancel(&mut self, epoch: SharedViewEpoch) {
        match self.pending.iter().position(|entry| entry.0 == epoch) {
            Some(i) if matches!(self.pending[i].1, EpochRetirement::Reserved) => {
                self.pending.remove(i);
            }
            _ => self.poisoned = true,
        }
    }

    pub(super) fn attach(&mut self, epoch: SharedViewEpoch, receipt: R) {
        let now = std::time::Instant::now();
        match self.pending.iter_mut().find(|entry| entry.0 == epoch) {
            Some((_, state @ EpochRetirement::Reserved)) => *state = EpochRetirement::Receipt(receipt, now),
            _ => self.poisoned = true,
        }
    }

    pub(super) fn poison(&mut self, epoch: SharedViewEpoch) {
        match self.pending.iter_mut().find(|entry| entry.0 == epoch) {
            Some((_, state @ EpochRetirement::Reserved)) => *state = EpochRetirement::Poisoned,
            _ => self.poisoned = true,
        }
    }

    /// Extract completed epoch receipts into a flat retirement vector so callers drop COM fence
    /// handles strictly outside `SHARED_VIEW_EPOCHS`.
    pub(super) fn sweep_extracting(&mut self, complete: impl Fn(&R) -> bool) -> Vec<R> {
        let now = std::time::Instant::now();
        let mut retired = Vec::new();
        let mut kept = Vec::with_capacity(self.pending.len());
        for (epoch, state) in self.pending.drain(..) {
            match state {
                EpochRetirement::Receipt(receipt, attached_at) if complete(&receipt) => {
                    let dt_ms = now.saturating_duration_since(attached_at).as_millis() as u64;
                    let sample = dt_ms.min(5000);
                    self.latency_ema_ms = Some(match self.latency_ema_ms {
                        None => sample,
                        Some(old) => (old.saturating_mul(3) + sample) / 4,
                    });
                    retired.push(receipt);
                }
                other => kept.push((epoch, other)),
            }
        }
        self.pending = kept;
        retired
    }

    pub(super) fn oldest_inflight_receipt_age_ms(&self, now: std::time::Instant) -> u64 {
        self.pending
            .iter()
            .filter_map(|(_, state)| match state {
                EpochRetirement::Receipt(_, attached_at) => {
                    Some(now.saturating_duration_since(*attached_at).as_millis() as u64)
                }
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    #[cfg(test)]
    pub(super) fn sweep(&mut self, complete: impl Fn(&R) -> bool) {
        let _ = self.sweep_extracting(complete);
    }

    #[cfg(test)]
    pub(super) fn quiescent(&mut self, complete: impl Fn(&R) -> bool) -> bool {
        self.sweep(complete);
        !self.poisoned && self.pending.is_empty()
    }
}

pub(super) fn with_quiescent_epochs<R, T>(
    tracking_enabled: bool,
    epochs: &Mutex<SharedViewEpochs<R>>,
    complete: impl Fn(&R) -> bool,
    mutation: impl FnOnce() -> T,
) -> Option<T> {
    if !tracking_enabled {
        return None;
    }
    let (result, retired) = {
        let mut epochs = epochs.lock().unwrap();
        let retired = epochs.sweep_extracting(complete);
        if epochs.poisoned || !epochs.pending.is_empty() {
            (None, retired)
        } else {
            (Some(mutation()), retired)
        }
    };
    drop(retired);
    result
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum QuiesceError {
    Disabled,
    Poisoned,
    TimedOut,
}

/// Wait up to `timeout` for every tracked shared-view submission to complete, then run `mutation`
/// while holding the epoch lock so no new submission can cross the descriptor update. Never holds
/// `epochs` while waiting on receipts so concurrent `attach`/`cancel` calls finish cleanly.
///
/// When `gate_new_reserves` is `true` and `timeout > 0`, `epochs.draining` is incremented across
/// the bounded wait so `reserve_shared_view_epoch_on` briefly pauses new submissions (unless
/// `bypass_drain_gate()` becomes true) instead of starving the rewrite indefinitely.
#[allow(clippy::too_many_arguments)]
pub(super) fn with_quiescent_epochs_wait_with<R: Clone, T>(
    tracking_enabled: bool,
    epochs: &Mutex<SharedViewEpochs<R>>,
    cv: Option<&std::sync::Condvar>,
    complete: impl Fn(&R) -> bool,
    wait_receipts: impl Fn(&[R], std::time::Instant) -> bool,
    gate_new_reserves: bool,
    should_abort: impl Fn() -> bool,
    timeout: std::time::Duration,
    mutation: impl FnOnce() -> T,
) -> Result<T, QuiesceError> {
    if !tracking_enabled {
        return Err(QuiesceError::Disabled);
    }
    struct DrainGuard<'a, R> {
        epochs: &'a Mutex<SharedViewEpochs<R>>,
        cv: Option<&'a std::sync::Condvar>,
        armed: bool,
    }
    impl<R> Drop for DrainGuard<'_, R> {
        fn drop(&mut self) {
            if self.armed {
                if let Ok(mut g) = self.epochs.lock() {
                    g.draining = g.draining.saturating_sub(1);
                }
                if let Some(cv) = self.cv {
                    cv.notify_all();
                }
            }
        }
    }
    let deadline = std::time::Instant::now() + timeout;
    let mut drain_guard = DrainGuard { epochs, cv, armed: false };
    loop {
        let (receipts, has_reserved, retired) = {
            let mut g = epochs.lock().unwrap();
            let retired = g.sweep_extracting(&complete);
            if g.poisoned {
                let notify = if drain_guard.armed {
                    g.draining = g.draining.saturating_sub(1);
                    drain_guard.armed = false;
                    true
                } else {
                    false
                };
                drop(g);
                if notify {
                    if let Some(cv) = cv {
                        cv.notify_all();
                    }
                }
                drop(retired);
                return Err(QuiesceError::Poisoned);
            }
            if g.pending.is_empty() {
                let result = mutation();
                let notify = if drain_guard.armed {
                    g.draining = g.draining.saturating_sub(1);
                    drain_guard.armed = false;
                    true
                } else {
                    false
                };
                drop(g);
                if notify {
                    if let Some(cv) = cv {
                        cv.notify_all();
                    }
                }
                drop(retired);
                return Ok(result);
            }
            let mut receipts = Vec::new();
            let mut has_reserved = false;
            let mut saw_poisoned = false;
            for (_, state) in &g.pending {
                match state {
                    EpochRetirement::Receipt(r, _) => receipts.push(r.clone()),
                    EpochRetirement::Reserved => has_reserved = true,
                    EpochRetirement::Poisoned => {
                        saw_poisoned = true;
                        break;
                    }
                }
            }
            if saw_poisoned {
                let notify = if drain_guard.armed {
                    g.draining = g.draining.saturating_sub(1);
                    drain_guard.armed = false;
                    true
                } else {
                    false
                };
                drop(g);
                if notify {
                    if let Some(cv) = cv {
                        cv.notify_all();
                    }
                }
                drop(retired);
                return Err(QuiesceError::Poisoned);
            }
            if timeout.is_zero() || should_abort() || std::time::Instant::now() >= deadline {
                let notify = if drain_guard.armed {
                    g.draining = g.draining.saturating_sub(1);
                    drain_guard.armed = false;
                    true
                } else {
                    false
                };
                drop(g);
                if notify {
                    if let Some(cv) = cv {
                        cv.notify_all();
                    }
                }
                drop(retired);
                return Err(QuiesceError::TimedOut);
            }
            if gate_new_reserves && !drain_guard.armed {
                g.draining += 1;
                drain_guard.armed = true;
            }
            (receipts, has_reserved, retired)
        };
        drop(retired);
        if !receipts.is_empty() {
            if !wait_receipts(&receipts, deadline) {
                return Err(QuiesceError::TimedOut);
            }
        } else if has_reserved {
            if let Some(cv) = cv {
                let mut g = epochs.lock().unwrap();
                if !g.poisoned
                    && !g.pending.is_empty()
                    && g.pending.iter().all(|(_, s)| matches!(s, EpochRetirement::Reserved))
                {
                    let rem = deadline.saturating_duration_since(std::time::Instant::now());
                    if rem.is_zero() {
                        drop(g);
                        return Err(QuiesceError::TimedOut);
                    }
                    g.reserved_waiters += 1;
                    let (mut g, _) = cv.wait_timeout(g, rem.min(std::time::Duration::from_millis(5))).unwrap();
                    g.reserved_waiters = g.reserved_waiters.saturating_sub(1);
                    drop(g);
                }
            } else {
                std::thread::yield_now();
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        }
    }
}

/// Wait up to `timeout` for every tracked shared-view submission to complete, then run `mutation`
/// while holding the epoch lock so no new submission can cross the descriptor update. Never holds
/// `epochs` while sleeping so concurrent `attach`/`cancel` calls can finish cleanly.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn with_quiescent_epochs_wait<R: Clone, T>(
    tracking_enabled: bool,
    epochs: &Mutex<SharedViewEpochs<R>>,
    complete: impl Fn(&R) -> bool,
    timeout: std::time::Duration,
    mutation: impl FnOnce() -> T,
) -> Result<T, QuiesceError> {
    with_quiescent_epochs_wait_with(
        tracking_enabled,
        epochs,
        None,
        &complete,
        |receipts, deadline| {
            while !receipts.iter().all(&complete) {
                if std::time::Instant::now() >= deadline {
                    return false;
                }
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
            true
        },
        false,
        || false,
        timeout,
        mutation,
    )
}

pub(super) static SHARED_VIEW_EPOCHS: Mutex<SharedViewEpochs<super::super::alloc_pool::SubmissionReceipt>> =
    Mutex::new(SharedViewEpochs::new());
pub(super) static SHARED_VIEW_EPOCHS_CV: std::sync::Condvar = std::sync::Condvar::new();

pub(super) fn reserve_shared_view_epoch_on<R>(
    epochs: &Mutex<SharedViewEpochs<R>>,
    cv: &std::sync::Condvar,
    complete: impl Fn(&R) -> bool,
    bypass_drain_gate: impl Fn() -> bool,
) -> SharedViewEpoch {
    let (epoch, retired) = {
        let mut g = epochs.lock().unwrap();
        while g.draining > 0 && !bypass_drain_gate() {
            let (next, _) = cv.wait_timeout(g, std::time::Duration::from_millis(2)).unwrap();
            g = next;
        }
        let retired = g.sweep_extracting(complete);
        (g.reserve(), retired)
    };
    drop(retired);
    epoch
}

pub(in crate::hle::d3d12x) fn reserve_shared_view_epoch() -> SharedViewEpoch {
    reserve_shared_view_epoch_on(
        &SHARED_VIEW_EPOCHS,
        &SHARED_VIEW_EPOCHS_CV,
        super::super::alloc_pool::SubmissionReceipt::is_complete,
        || {
            super::super::deferred_queue::has_held_queues()
                || (!allow_drain_gate_with_armed_waits()
                    && super::super::list_x::has_armed_gpu_waits())
        },
    )
}

pub(in crate::hle::d3d12x) fn cancel_shared_view_epoch(epoch: SharedViewEpoch) {
    let notify = {
        let mut epochs = SHARED_VIEW_EPOCHS.lock().unwrap();
        epochs.cancel(epoch);
        epochs.reserved_waiters > 0
    };
    if notify {
        SHARED_VIEW_EPOCHS_CV.notify_all();
    }
}

pub(in crate::hle::d3d12x) fn attach_shared_view_epoch(epoch: SharedViewEpoch, receipt: super::super::alloc_pool::SubmissionReceipt) {
    let notify = {
        let mut epochs = SHARED_VIEW_EPOCHS.lock().unwrap();
        epochs.attach(epoch, receipt);
        epochs.reserved_waiters > 0
    };
    if notify {
        SHARED_VIEW_EPOCHS_CV.notify_all();
    }
}

pub(in crate::hle::d3d12x) fn poison_shared_view_epoch(epoch: SharedViewEpoch) {
    let notify = {
        let mut epochs = SHARED_VIEW_EPOCHS.lock().unwrap();
        epochs.poison(epoch);
        epochs.reserved_waiters > 0
    };
    if notify {
        SHARED_VIEW_EPOCHS_CV.notify_all();
    }
}

/// Run a descriptor mutation only while every tracked shared-view submission is retired, holding
/// the epoch lock until the mutation ends so a new reservation cannot cross the check. This lock
/// is outermost: the closure may take descriptor backing/tracker locks, but must not submit GPU
/// work or call anything that reserves another shared-view epoch.
///
/// A missing post-execute receipt permanently returns `None`, so an untracked submission (or a
/// reused queue address) can never be mistaken for quiescence.
#[allow(dead_code)] // consumed by the later descriptor-rewrite stage
pub(in crate::hle::d3d12x) fn with_quiescent_shared_view_heap<T>(mutation: impl FnOnce() -> T) -> Option<T> {
    with_quiescent_epochs(
        srv_tracking_enabled(), &SHARED_VIEW_EPOCHS, super::super::alloc_pool::SubmissionReceipt::is_complete, mutation,
    )
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::hle::d3d12x) struct SrvSlot {
    pub(super) heap_generation: u64,
    pub(super) slot: u32,
}

impl SrvSlot {
    pub(super) fn of(slot: &super::super::console_heap::Slot) -> Self {
        Self { heap_generation: slot.generation, slot: slot.k }
    }
}

/// Monotonic milliseconds since the first call (used for SRV creation age and census scheduling).
pub(super) fn tracked_srv_process_elapsed_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    start.elapsed().as_millis().min(u64::MAX as u128) as u64
}

/// Numeric COM identities are never dereferenced here. Resource and heap lifetime hooks remove
/// them; a later descriptor-generation design must still prove queue-fence safety before use.
#[derive(Clone, Copy)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct TrackedSrv {
    pub(super) generation: u64,
    pub(super) device: usize,
    pub(super) resource: usize,
    pub(super) pc_srv: u64,
    pub(super) shared_srv: u64,
    pub(super) index: u32,
    pub(super) desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC>,
    /// Exact UCL ABI descriptor bytes written for this logical generation. Only shared-heap slots
    /// are tracked: their global word-0 index makes an unhooked raw overwrite observable.
    pub(super) words: [u32; 8],
    pub(super) created_ms: u64,
    pub(super) points_at_placeholder: bool,
}

/// Lightweight metadata for a sampled texture SRV created in a non-shared CPU staging console
/// descriptor heap (`slot.shared_srv == 0`). When `CopyDescriptors` copies a staging slot into a
/// shader-visible shared heap, this promotes the destination into `TrackedSrvs::by_slot` and lets
/// `copy_console_slots` apply active mip clamping immediately instead of copying an unclamped (or
/// stale-clamped) staging PC descriptor into `GLOBAL`.
#[derive(Clone, Copy)]
pub(super) struct StagingSrv {
    pub(super) resource: usize,
    pub(super) desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC>,
    pub(super) words: [u32; 8],
    /// True if the staging descriptor's PC SRV was created while clamped (or copied from a shared
    /// slot that may have been clamped/rewritten), so promoting it into a shader-visible slot must
    /// re-create the PC SRV at `dst` with current clamp state even if `refused_min_mip` is now `0`.
    pub(super) may_be_clamped: bool,
    pub(super) created_ms: u64,
    pub(super) points_at_placeholder: bool,
}

/// Compact slot set for `TrackedSrvs::by_resource`: avoids a `HashSet` heap allocation for the
/// common single-view-per-resource case while scaling to O(1) insert/remove for multi-view ones.
enum SlotSet {
    One(SrvSlot),
    Many(HashSet<SrvSlot>),
}

impl SlotSet {
    fn insert(&mut self, slot: SrvSlot) {
        match self {
            Self::One(existing) => {
                if *existing != slot {
                    let mut set = HashSet::with_capacity(2);
                    set.insert(*existing);
                    set.insert(slot);
                    *self = Self::Many(set);
                }
            }
            Self::Many(set) => {
                set.insert(slot);
            }
        }
    }

    /// Remove `slot` and return `true` when the set becomes empty.
    fn remove(&mut self, slot: &SrvSlot) -> bool {
        match self {
            Self::One(existing) => existing == slot,
            Self::Many(set) => {
                set.remove(slot);
                set.is_empty()
            }
        }
    }

    fn for_each(&self, mut f: impl FnMut(SrvSlot)) {
        match self {
            Self::One(slot) => f(*slot),
            Self::Many(set) => {
                for &slot in set {
                    f(slot);
                }
            }
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::One(_) => 1,
            Self::Many(set) => set.len(),
        }
    }
}

#[derive(Default)]
pub(super) struct TrackedSrvs {
    pub(super) next_generation: u64,
    pub(super) by_slot: HashMap<SrvSlot, TrackedSrv>,
    /// Exact reverse index: resource -> tracked slots naming it (`O(ended)` resource retirement).
    by_resource: HashMap<usize, SlotSet>,
    /// Exact reverse index: heap_generation -> tracked slots in that heap (`O(ended)` heap retirement).
    by_heap: HashMap<u64, HashSet<SrvSlot>>,
    /// Lightweight metadata for sampled texture SRVs in non-shared CPU staging heaps
    /// (`slot.shared_srv == 0`), promoted into `by_slot` on `CopyDescriptors` to a shared heap.
    pub(super) staging_by_slot: HashMap<SrvSlot, StagingSrv>,
    staging_by_resource: HashMap<usize, SlotSet>,
    staging_by_heap: HashMap<u64, HashSet<SrvSlot>>,
}

impl TrackedSrvs {
    fn unlink_from_resource(by_resource: &mut HashMap<usize, SlotSet>, resource: usize, slot: &SrvSlot) {
        if let std::collections::hash_map::Entry::Occupied(mut o) = by_resource.entry(resource) {
            if o.get_mut().remove(slot) {
                o.remove();
            }
        }
    }

    fn unlink_from_heap(by_heap: &mut HashMap<u64, HashSet<SrvSlot>>, slot: &SrvSlot) {
        if let std::collections::hash_map::Entry::Occupied(mut o) = by_heap.entry(slot.heap_generation) {
            o.get_mut().remove(slot);
            if o.get().is_empty() {
                o.remove();
            }
        }
    }

    pub(super) fn remove_slot(&mut self, slot: &SrvSlot) -> Option<TrackedSrv> {
        let entry = self.by_slot.remove(slot)?;
        Self::unlink_from_resource(&mut self.by_resource, entry.resource, slot);
        Self::unlink_from_heap(&mut self.by_heap, slot);
        Some(entry)
    }

    pub(super) fn remove_staging_slot(&mut self, slot: &SrvSlot) -> Option<StagingSrv> {
        let entry = self.staging_by_slot.remove(slot)?;
        Self::unlink_from_resource(&mut self.staging_by_resource, entry.resource, slot);
        Self::unlink_from_heap(&mut self.staging_by_heap, slot);
        Some(entry)
    }

    fn insert_staging_slot(&mut self, slot: SrvSlot, entry: StagingSrv) {
        debug_assert!(!self.staging_by_slot.contains_key(&slot));
        let resource = entry.resource;
        self.staging_by_slot.insert(slot, entry);
        match self.staging_by_resource.entry(resource) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(SlotSet::One(slot));
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                o.get_mut().insert(slot);
            }
        }
        self.staging_by_heap.entry(slot.heap_generation).or_default().insert(slot);
    }

    pub(super) fn write_staging(&mut self, slot: SrvSlot, entry: Option<StagingSrv>) {
        self.remove_staging_slot(&slot);
        if let Some(entry) = entry {
            self.insert_staging_slot(slot, entry);
        }
    }

    /// O(1) check for whether any tracked shared-heap SRV currently names `resource`.
    pub(super) fn has_resource(&self, resource: usize) -> bool {
        self.by_resource.contains_key(&resource)
    }

    /// Number of tracked shared-heap SRV slots currently naming `resource`.
    pub(super) fn slot_count_for_resource(&self, resource: usize) -> usize {
        self.by_resource.get(&resource).map_or(0, SlotSet::len)
    }

    /// Collect all currently tracked `(SrvSlot, TrackedSrv)` entries naming `resource`.
    pub(super) fn collect_entries_for_resource(&self, resource: usize) -> Vec<(SrvSlot, TrackedSrv)> {
        let Some(slots) = self.by_resource.get(&resource) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(slots.len());
        slots.for_each(|slot| {
            if let Some(&entry) = self.by_slot.get(&slot) {
                out.push((slot, entry));
            }
        });
        out
    }

    /// Collect `(slot, generation)` candidates naming any resource in `targets` (excluding
    /// `done_pairs`) in `O(|targets| * views_per_target)` via the `by_resource` reverse index.
    pub(super) fn collect_candidates_for_resources(
        &self,
        targets: &HashMap<usize, std::time::Instant>,
        done_pairs: &HashSet<(SrvSlot, u64)>,
    ) -> Vec<(SrvSlot, u64)> {
        let mut out = Vec::new();
        for &res in targets.keys() {
            let Some(slots) = self.by_resource.get(&res) else { continue };
            slots.for_each(|slot| {
                if let Some(entry) = self.by_slot.get(&slot) {
                    let pair = (slot, entry.generation);
                    if !done_pairs.contains(&pair) {
                        out.push(pair);
                    }
                }
            });
        }
        out
    }

    pub(super) fn pending_generation_targets(
        &self, targets: &HashMap<usize, std::time::Instant>, done: &HashSet<(SrvSlot, u64)>,
    ) -> Vec<(usize, std::time::Instant)> {
        let mut retry = Vec::new();
        for (&res, &since) in targets {
            let Some(slots) = self.by_resource.get(&res) else { continue };
            let mut pending = false;
            slots.for_each(|slot| {
                pending |= self.by_slot.get(&slot)
                    .is_some_and(|entry| !done.contains(&(slot, entry.generation)));
            });
            if pending { retry.push((res, since)); }
        }
        retry
    }

    /// Record all currently tracked `(slot, generation)` pairs naming a resource in `targets` into
    /// `done_pairs` in `O(|targets| * views_per_target)` via `by_resource`.
    #[cfg(test)]
    pub(super) fn mark_done_pairs_for_resources(
        &self,
        targets: &HashMap<usize, std::time::Instant>,
        done_pairs: &mut HashSet<(SrvSlot, u64)>,
    ) {
        for &res in targets.keys() {
            let Some(slots) = self.by_resource.get(&res) else { continue };
            slots.for_each(|slot| {
                if let Some(entry) = self.by_slot.get(&slot) {
                    done_pairs.insert((slot, entry.generation));
                }
            });
        }
    }

    fn insert_slot(&mut self, slot: SrvSlot, entry: TrackedSrv) {
        debug_assert!(!self.by_slot.contains_key(&slot));
        let resource = entry.resource;
        self.by_slot.insert(slot, entry);
        match self.by_resource.entry(resource) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(SlotSet::One(slot));
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                o.get_mut().insert(slot);
            }
        }
        self.by_heap.entry(slot.heap_generation).or_default().insert(slot);
    }

    pub(super) fn write_with_delta(&mut self, slot: SrvSlot, entry: Option<TrackedSrv>) -> (Option<usize>, Option<usize>) {
        let removed = self.remove_slot(&slot).map(|e| e.resource);
        let inserted = if let Some(mut entry) = entry {
            let res = entry.resource;
            self.next_generation = self.next_generation.wrapping_add(1).max(1);
            entry.generation = self.next_generation;
            self.insert_slot(slot, entry);
            Some(res)
        } else {
            None
        };
        (removed, inserted)
    }

    #[cfg(test)]
    pub(super) fn write(&mut self, slot: SrvSlot, entry: Option<TrackedSrv>) {
        let _ = self.write_with_delta(slot, entry);
    }

    pub(super) fn copy_range_with_effects(
        &mut self,
        device: usize,
        copies: &[(SrvSlot, u64, u64, u32, SrvSlot, bool, bool, [u32; 8], [u32; 8])],
    ) -> (Vec<(usize, isize)>, Vec<(usize, super::super::real::ViewAtPinFlags)>) {
        #[derive(Clone, Copy)]
        enum CopySource {
            Shared(TrackedSrv),
            Staging(StagingSrv),
        }
        let sources: Vec<_> = copies
            .iter()
            .map(|(src, _, _, _, _, src_shared, ..)| {
                if *src_shared {
                    self.by_slot.get(src).copied().map(CopySource::Shared)
                } else {
                    self.staging_by_slot.get(src).copied().map(CopySource::Staging)
                }
            })
            .collect();
        let mut deltas: HashMap<usize, isize> = HashMap::new();
        let mut pins: Vec<(usize, super::super::real::ViewAtPinFlags)> = Vec::new();
        for ((_, pc_srv, shared_srv, index, dst, src_shared, dst_shared, source_words, destination_words), source) in
            copies.iter().zip(sources)
        {
            let matched: Option<(usize, Option<D3D12_SHADER_RESOURCE_VIEW_DESC>, bool, u64, bool)> = match source {
                Some(CopySource::Shared(entry)) => {
                    if entry.words != *source_words {
                        // Source slot was tracked for `entry.resource`, but its console words no
                        // longer match (raw in-place overwrite). `copy_console_slots` already copied
                        // and published the PC descriptor of `entry.resource` into `dst` without
                        // tracking `dst`: pin `RAW_OVERWRITE` so sweep never releases `entry.resource`.
                        pins.push((entry.resource, super::super::real::ViewAtPinFlags::RAW_OVERWRITE));
                        None
                    } else {
                        if *src_shared && !*dst_shared {
                            pins.push((entry.resource, super::super::real::ViewAtPinFlags::COPY_NON_SHARED));
                        }
                        Some((entry.resource, entry.desc, true, entry.created_ms, entry.points_at_placeholder))
                    }
                }
                Some(CopySource::Staging(entry)) => (entry.words == *source_words)
                    .then_some((entry.resource, entry.desc, entry.may_be_clamped, entry.created_ms, entry.points_at_placeholder)),
                None => None,
            };
            let entry = (*dst_shared).then(|| {
                matched.map(|(resource, desc, _, created_ms, points_at_placeholder)| TrackedSrv {
                    generation: 0,
                    device,
                    resource,
                    pc_srv: *pc_srv,
                    shared_srv: *shared_srv,
                    index: *index,
                    desc,
                    words: *destination_words,
                    created_ms,
                    points_at_placeholder,
                })
            }).flatten();
            let (removed, inserted) = self.write_with_delta(*dst, entry);
            if removed != inserted {
                if let Some(old_r) = removed {
                    *deltas.entry(old_r).or_insert(0) -= 1;
                }
                if let Some(new_r) = inserted {
                    *deltas.entry(new_r).or_insert(0) += 1;
                }
            }
            if !*dst_shared {
                let staging_entry = matched.map(|(resource, desc, may_be_clamped, created_ms, points_at_placeholder)| StagingSrv {
                    resource,
                    desc,
                    words: *destination_words,
                    may_be_clamped,
                    created_ms,
                    points_at_placeholder,
                });
                self.write_staging(*dst, staging_entry);
            }
        }
        let net_deltas = deltas.into_iter().filter(|&(_, d)| d != 0).collect();
        (net_deltas, pins)
    }

    #[cfg(test)]
    pub(super) fn copy_range(
        &mut self,
        device: usize,
        copies: &[(SrvSlot, u64, u64, u32, SrvSlot, bool, [u32; 8], [u32; 8])],
    ) {
        let adapted: Vec<_> = copies
            .iter()
            .map(|&(src, pc_srv, shared_srv, index, dst, track_source, sw, dw)| {
                (src, pc_srv, shared_srv, index, dst, track_source, track_source, sw, dw)
            })
            .collect();
        let _ = self.copy_range_with_effects(device, &adapted);
    }

    /// `O(ended)` heap reclamation via `by_heap` / `staging_by_heap` reverse indices (never scans unrelated live slots).
    pub(super) fn forget_heap_with_deltas(&mut self, generation: u64) -> Vec<(usize, isize)> {
        if let Some(staging_slots) = self.staging_by_heap.remove(&generation) {
            for slot in staging_slots {
                if let Some(entry) = self.staging_by_slot.remove(&slot) {
                    Self::unlink_from_resource(&mut self.staging_by_resource, entry.resource, &slot);
                }
            }
        }
        let Some(slots) = self.by_heap.remove(&generation) else {
            return Vec::new();
        };
        let mut deltas: HashMap<usize, isize> = HashMap::new();
        for slot in slots {
            if let Some(entry) = self.by_slot.remove(&slot) {
                Self::unlink_from_resource(&mut self.by_resource, entry.resource, &slot);
                *deltas.entry(entry.resource).or_insert(0) -= 1;
            }
        }
        deltas.into_iter().filter(|&(_, d)| d != 0).collect()
    }

    /// `O(ended)` resource reclamation via `by_resource` / `staging_by_resource` reverse indices (never scans all live SRVs).
    pub(super) fn forget_resource_with_delta(&mut self, resource: usize) -> isize {
        if let Some(staging_slots) = self.staging_by_resource.remove(&resource) {
            staging_slots.for_each(|slot| {
                if let Some(entry) = self.staging_by_slot.remove(&slot) {
                    debug_assert_eq!(entry.resource, resource);
                    Self::unlink_from_heap(&mut self.staging_by_heap, &slot);
                }
            });
        }
        let Some(slots) = self.by_resource.remove(&resource) else {
            return 0;
        };
        let mut removed = 0isize;
        match slots {
            SlotSet::One(slot) => {
                if let Some(entry) = self.by_slot.remove(&slot) {
                    debug_assert_eq!(entry.resource, resource);
                    Self::unlink_from_heap(&mut self.by_heap, &slot);
                    removed -= 1;
                }
            }
            SlotSet::Many(set) => {
                for slot in set {
                    if let Some(entry) = self.by_slot.remove(&slot) {
                        debug_assert_eq!(entry.resource, resource);
                        Self::unlink_from_heap(&mut self.by_heap, &slot);
                        removed -= 1;
                    }
                }
            }
        }
        removed
    }

    #[cfg(test)]
    pub(super) fn assert_reverse_indices_consistent(&self) {
        let mut res_slots: HashMap<usize, HashSet<SrvSlot>> = HashMap::new();
        let mut heap_slots: HashMap<u64, HashSet<SrvSlot>> = HashMap::new();
        for (&slot, entry) in &self.by_slot {
            res_slots.entry(entry.resource).or_default().insert(slot);
            heap_slots.entry(slot.heap_generation).or_default().insert(slot);
        }
        assert_eq!(self.by_resource.len(), res_slots.len(), "by_resource key count mismatch");
        for (res, expected) in &res_slots {
            match self.by_resource.get(res) {
                Some(SlotSet::One(s)) => {
                    assert_eq!(expected.len(), 1);
                    assert!(expected.contains(s));
                }
                Some(SlotSet::Many(set)) => assert_eq!(set, expected),
                None => panic!("missing resource {res:#x} in by_resource"),
            }
        }
        assert_eq!(self.by_heap, heap_slots, "by_heap mismatch");

        let mut st_res_slots: HashMap<usize, HashSet<SrvSlot>> = HashMap::new();
        let mut st_heap_slots: HashMap<u64, HashSet<SrvSlot>> = HashMap::new();
        for (&slot, entry) in &self.staging_by_slot {
            st_res_slots.entry(entry.resource).or_default().insert(slot);
            st_heap_slots.entry(slot.heap_generation).or_default().insert(slot);
        }
        assert_eq!(self.staging_by_resource.len(), st_res_slots.len(), "staging_by_resource key count mismatch");
        for (res, expected) in &st_res_slots {
            match self.staging_by_resource.get(res) {
                Some(SlotSet::One(s)) => {
                    assert_eq!(expected.len(), 1);
                    assert!(expected.contains(s));
                }
                Some(SlotSet::Many(set)) => assert_eq!(set, expected),
                None => panic!("missing resource {res:#x} in staging_by_resource"),
            }
        }
        assert_eq!(self.staging_by_heap, st_heap_slots, "staging_by_heap mismatch");
    }

    /// Apply raw-memory observations made without this lock. A concurrent tracked overwrite has
    /// another logical generation and is omitted from this snapshot rather than judged against
    /// words observed for its predecessor.
    pub(super) fn reconcile_observed_with_effects(
        &mut self,
        observed: &[(SrvSlot, u64, Option<[u32; 8]>)],
    ) -> (Vec<(SrvSlot, TrackedSrv)>, Vec<(usize, isize)>, Vec<usize>) {
        let mut snapshot = Vec::new();
        let mut deltas: HashMap<usize, isize> = HashMap::new();
        let mut raw_pins: Vec<usize> = Vec::new();
        for &(slot, generation, words) in observed {
            let Some(entry) = self.by_slot.get(&slot).copied().filter(|entry| entry.generation == generation) else { continue };
            if words == Some(entry.words) {
                snapshot.push((slot, entry));
            } else {
                self.remove_slot(&slot);
                *deltas.entry(entry.resource).or_insert(0) -= 1;
                raw_pins.push(entry.resource);
            }
        }
        let net_deltas = deltas.into_iter().filter(|&(_, d)| d != 0).collect();
        (snapshot, net_deltas, raw_pins)
    }

    #[cfg(test)]
    pub(super) fn reconcile_observed(&mut self, observed: &[(SrvSlot, u64, Option<[u32; 8]>)]) -> Vec<(SrvSlot, TrackedSrv)> {
        self.reconcile_observed_with_effects(observed).0
    }
}

pub(super) static TRACKED_SRVS: Mutex<Option<TrackedSrvs>> = Mutex::new(None);
/// Live count of tracked non-shared CPU staging SRVs in global `TRACKED_SRVS` for O(1) fast paths.
static STAGING_SRV_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) static TRACKED_SRV_WRITES: Mutex<()> = Mutex::new(());
static TRACKED_SRV_LIFETIMES: Mutex<()> = Mutex::new(());

pub(in crate::hle::d3d12x) type TrackedSrvWriteGuard = std::sync::MutexGuard<'static, ()>;
pub(in crate::hle::d3d12x) type TrackedSrvLifetimeGuard = std::sync::MutexGuard<'static, ()>;

/// Serialize an entire hooked descriptor mutation while tracking is enabled. Operation tokens
/// alone order hook starts, not native/console writes that complete in the opposite order.
pub(in crate::hle::d3d12x) fn lock_tracked_srv_write() -> Option<TrackedSrvWriteGuard> {
    srv_tracking_enabled().then(|| TRACKED_SRV_WRITES.lock().unwrap())
}

/// Exclude final native resource Release while a tracked entry is turned into a strong owner.
/// This is deliberately distinct from `TRACKED_SRV_WRITES`: descriptor hooks hold the write gate
/// across driver calls which may make a temporary, non-final resource Release.
pub(in crate::hle::d3d12x) fn lock_tracked_srv_lifetime() -> Option<TrackedSrvLifetimeGuard> {
    srv_tracking_enabled().then(|| TRACKED_SRV_LIFETIMES.lock().unwrap())
}

/// Whether views of `resource` are tracked: those of placed textures for `UCL_TEXTURE_BUDGET_EVICT`,
/// those of deferred textures until they materialize, lazy-level reserved textures while
/// `UCL_REFUSED_MIP_CLAMP` and a residency budget (or active clamp) are enabled, and (when
/// `UCL_VIEW_AT_RELEASE=1`) live view-by-address resources even after deferred materialization.
pub(super) fn tracks_srvs_of(resource: usize) -> bool {
    (budget_evict_enabled() && is_placed_texture(resource))
        || is_unmaterialized_deferred(resource)
        || should_track_lazy_srv_for_refused_clamp(resource)
        || dead_textures::tracks_srvs_of(resource)
        || super::super::real::view_at_tracks_srvs(resource)
}

/// Record the descriptor currently in `slot`. `None` clears an SRV overwritten by another view.
/// When `known_view_at` is true, avoids an extra `MADE` lookup in `tracks_srvs_of`.
/// When `release_lease` is true, atomically decrements `in_flight` under the same `MADE` lock
/// acquisition as the descriptor delta and returns `true` iff the lease was released.
/// Clear `points_at_placeholder` for `(slot, generation)` pairs rewritten to their real resource.
pub(super) fn clear_points_at_placeholder(slots: &HashSet<(SrvSlot, u64)>) {
    if slots.is_empty() || !srv_tracking_enabled() {
        return;
    }
    let mut guard = TRACKED_SRVS.lock().unwrap();
    if let Some(tracked) = guard.as_mut() {
        for &(slot, generation) in slots {
            if let Some(entry) = tracked.by_slot.get_mut(&slot) {
                if entry.generation == generation {
                    entry.points_at_placeholder = false;
                }
            }
        }
    }
}

/// Clear `points_at_placeholder` for a single descriptor slot rebound directly onto its real
/// materialized resource (e.g. `CopyDescriptors` via `materialized_shared_deferred_copies`).
pub(in crate::hle::d3d12x) fn clear_points_at_placeholder_for_slot(slot: &super::super::console_heap::Slot) {
    if !srv_tracking_enabled() || slot.shared_srv == 0 {
        return;
    }
    let key = SrvSlot::of(slot);
    let mut guard = TRACKED_SRVS.lock().unwrap();
    if let Some(tracked) = guard.as_mut() {
        if let Some(entry) = tracked.by_slot.get_mut(&key) {
            entry.points_at_placeholder = false;
        }
    }
}

pub(in crate::hle::d3d12x) fn track_srv_with_lease(
    device: usize,
    resource: usize,
    slot: &super::super::console_heap::Slot,
    desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC>,
    words: [u32; 8],
    known_view_at: bool,
    release_lease: bool,
) -> bool {
    track_srv_with_lease_and_placeholder(device, resource, slot, desc, words, known_view_at, release_lease, false)
}

pub(in crate::hle::d3d12x) fn track_srv_with_lease_and_placeholder(
    device: usize,
    resource: usize,
    slot: &super::super::console_heap::Slot,
    desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC>,
    words: [u32; 8],
    known_view_at: bool,
    release_lease: bool,
    points_at_placeholder: bool,
) -> bool {
    let created_ms = tracked_srv_process_elapsed_ms();
    let texture_view = desc.is_none_or(|v| {
        v.ViewDimension != D3D12_SRV_DIMENSION_BUFFER && v.ViewDimension != D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE
    });
    if !srv_tracking_enabled() {
        if resource != 0 && texture_view {
            mark_untracked_srv(resource);
        }
        return false;
    }
    if slot.shared_srv == 0 {
        if resource != 0 && texture_view {
            // Keep Layer 4B fail-closed pin: non-shared staging memory cannot be rewritten in-place
            // if copied via raw CPU memory copy instead of `CopyDescriptors`.
            mark_untracked_srv(resource);
        }
        let entry = (resource != 0
            && texture_view
            && (known_view_at || tracks_srvs_of(resource) || is_deferred(resource)))
        .then(|| {
            let real_key = materialized_resource(resource).map_or(resource, |r| r.as_raw() as usize);
            let may_be_clamped = target_has_active_mip_clamp_or_pressure(real_key);
            StagingSrv {
                resource,
                desc,
                words,
                may_be_clamped,
                created_ms,
                points_at_placeholder,
            }
        });
        let mut guard = TRACKED_SRVS.lock().unwrap();
        let tracked = guard.get_or_insert_with(Default::default);
        tracked.write_staging(SrvSlot::of(slot), entry);
        STAGING_SRV_COUNT.store(tracked.staging_by_slot.len(), std::sync::atomic::Ordering::Release);
        return false;
    }
    let entry = (resource != 0 && texture_view && (known_view_at || tracks_srvs_of(resource))).then_some(TrackedSrv {
        generation: 0,
        device,
        resource,
        pc_srv: slot.pc_srv,
        shared_srv: slot.shared_srv,
        index: slot.index,
        desc,
        words,
        created_ms,
        points_at_placeholder,
    });
    if resource != 0 && texture_view && entry.is_none() {
        mark_untracked_srv(resource);
    }
    let mut guard = TRACKED_SRVS.lock().unwrap();
    let (removed, inserted) = guard.get_or_insert_with(Default::default).write_with_delta(SrvSlot::of(slot), entry);
    let lease_res = if release_lease { resource } else { 0 };
    if removed != inserted || lease_res != 0 {
        let mut deltas = [(0usize, 0isize); 2];
        let mut n = 0usize;
        if removed != inserted {
            if let Some(old_r) = removed {
                deltas[n] = (old_r, -1);
                n += 1;
            }
            if let Some(new_r) = inserted {
                deltas[n] = (new_r, 1);
                n += 1;
            }
        }
        return super::super::real::view_at_apply_srv_effects_and_lease(&deltas[..n], &[], lease_res);
    }
    false
}

#[cfg(test)]
pub(super) fn track_srv(
    device: usize,
    resource: usize,
    slot: &super::super::console_heap::Slot,
    desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC>,
    words: [u32; 8],
) {
    let _ = track_srv_with_lease(device, resource, slot, desc, words, false, false);
}

pub(in crate::hle::d3d12x) fn clear_tracked_srv(slot: &super::super::console_heap::Slot) {
    if srv_tracking_enabled() {
        let mut guard = TRACKED_SRVS.lock().unwrap();
        let tracked = guard.get_or_insert_with(Default::default);
        if slot.shared_srv == 0 {
            tracked.write_staging(SrvSlot::of(slot), None);
            STAGING_SRV_COUNT.store(tracked.staging_by_slot.len(), std::sync::atomic::Ordering::Release);
            return;
        }
        let (removed, _) = tracked.write_with_delta(SrvSlot::of(slot), None);
        if let Some(old_r) = removed {
            super::super::real::view_at_apply_srv_effects(&[(old_r, -1)], &[]);
        }
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn is_srv_tracked_for_test(slot: &super::super::console_heap::Slot) -> bool {
    TRACKED_SRVS
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|tracked| tracked.by_slot.contains_key(&SrvSlot::of(slot)))
}

/// Non-blocking snapshot of `(shared_tracked, staging_tracked)` SRV counts for `resource`.
/// Returns `None` if `TRACKED_SRVS` is currently contended so callers outside `vram` never block
/// or risk lock-order inversion.
pub(in crate::hle::d3d12x) fn try_tracked_srv_counts(resource: usize) -> Option<(usize, usize)> {
    if resource == 0 || !srv_tracking_enabled() {
        return Some((0, 0));
    }
    let g = TRACKED_SRVS.try_lock().ok()?;
    Some(g.as_ref().map_or((0, 0), |t| {
        (
            t.slot_count_for_resource(resource),
            t.staging_by_resource.get(&resource).map_or(0, SlotSet::len),
        )
    }))
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn tracked_srv_count_for_test(resource: usize) -> usize {
    TRACKED_SRVS
        .lock()
        .unwrap()
        .as_ref()
        .map_or(0, |tracked| tracked.slot_count_for_resource(resource))
}

pub(in crate::hle::d3d12x) fn copy_tracked_srvs(
    device: usize,
    copies: &[(super::super::console_heap::Slot, super::super::console_heap::Slot, [u32; 8], [u32; 8])],
) {
    if !srv_tracking_enabled() || copies.is_empty() {
        return;
    }
    let copies: Vec<_> = copies
        .iter()
        .map(|(src, dst, source_words, destination_words)| {
            (
                SrvSlot::of(src),
                dst.pc_srv,
                dst.shared_srv,
                dst.index,
                SrvSlot::of(dst),
                src.shared_srv != 0,
                dst.shared_srv != 0,
                *source_words,
                *destination_words,
            )
        })
        .collect();
    let mut guard = TRACKED_SRVS.lock().unwrap();
    let tracked = guard.get_or_insert_with(Default::default);
    let (deltas, pins) = tracked.copy_range_with_effects(device, &copies);
    STAGING_SRV_COUNT.store(tracked.staging_by_slot.len(), std::sync::atomic::Ordering::Release);
    for &(res, _) in &pins {
        mark_untracked_srv(res);
    }
    super::super::real::view_at_apply_srv_effects(&deltas, &pins);
}

/// A view copied into a console slot without a shared-heap place (`shared_srv == 0`) is not
/// tracked (`copy_range`): a copy of a deferred placeholder's view there would keep naming the
/// 4x4 placeholder after the texture materializes. Returns `(destination pc_srv, placeholder,
/// view)` for each such copy, read before `copy_tracked_srvs` replaces the destinations' entries;
/// the caller drops `TRACKED_SRV_WRITES` and hands them to `rebind_deferred_copies`.
pub(in crate::hle::d3d12x) fn untracked_deferred_copies(
    copies: &[(super::super::console_heap::Slot, super::super::console_heap::Slot, [u32; 8], [u32; 8])],
) -> Vec<(u64, usize, Option<D3D12_SHADER_RESOURCE_VIEW_DESC>)> {
    if !any_deferred() || !srv_tracking_enabled() {
        return Vec::new();
    }
    let found: Vec<_> = {
        let tracked = TRACKED_SRVS.lock().unwrap();
        let Some(tracked) = tracked.as_ref() else { return Vec::new() };
        copies
            .iter()
            .filter(|(src, dst, ..)| !dst.sampler && dst.shared_srv == 0 && src.shared_srv != 0)
            .filter_map(|(src, dst, source_words, _)| {
                tracked.by_slot.get(&SrvSlot::of(src)).filter(|e| e.words == *source_words).map(|e| (dst.pc_srv, e.resource, e.desc))
            })
            .collect()
    };
    found.into_iter().filter(|&(_, resource, _)| is_deferred(resource)).collect()
}

/// Shared-heap copies whose tracked source slot either:
/// - names a deferred placeholder that already has its real resource (`src.shared_srv != 0`), or
/// - comes from a tracked non-shared CPU staging slot (`src.shared_srv == 0 && dst.shared_srv != 0`)
///   whose target currently has an active mip clamp (or whose staging PC SRV was created clamped),
///   so `copy_console_slots` writes the accurately clamped real view to `dst.pc_srv` and republishes
///   the shared slot instead of blindly copying an unclamped (or stale-clamped) staging descriptor.
/// Read before `copy_tracked_srvs` updates destination entries so overlapping ranges inspect the
/// pre-copy source metadata; the caller still holds `TRACKED_SRV_WRITES`.
pub(in crate::hle::d3d12x) fn materialized_shared_deferred_copies(
    copies: &[(super::super::console_heap::Slot, super::super::console_heap::Slot, [u32; 8], [u32; 8])],
) -> Vec<(super::super::console_heap::Slot, usize, ID3D12Resource, Option<D3D12_SHADER_RESOURCE_VIEW_DESC>)> {
    let deferred_live = any_deferred();
    let staging_live = STAGING_SRV_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0;
    if !srv_tracking_enabled() || (!deferred_live && !staging_live) {
        return Vec::new();
    }
    let found: Vec<_> = {
        let tracked = TRACKED_SRVS.lock().unwrap();
        let Some(tracked) = tracked.as_ref() else { return Vec::new() };
        copies
            .iter()
            .filter(|(_, dst, ..)| !dst.sampler && dst.shared_srv != 0)
            .filter_map(|(src, dst, source_words, _)| {
                let src_slot = SrvSlot::of(src);
                if src.shared_srv != 0 {
                    if !deferred_live {
                        return None;
                    }
                    tracked
                        .by_slot
                        .get(&src_slot)
                        .filter(|e| e.words == *source_words)
                        .map(|e| (src_slot, *dst, e.resource, e.desc, false, false))
                } else {
                    if !staging_live {
                        return None;
                    }
                    tracked
                        .staging_by_slot
                        .get(&src_slot)
                        .filter(|e| e.words == *source_words)
                        .map(|e| (src_slot, *dst, e.resource, e.desc, true, e.may_be_clamped))
                }
            })
            .collect()
    };
    let mut out = Vec::with_capacity(found.len());
    for (src_slot, dst, resource, desc, from_staging, may_be_clamped) in found {
        if !from_staging {
            if let Some(real) = materialized_resource(resource) {
                out.push((dst, resource, real, desc));
            }
            continue;
        }
        if let Some(real) = materialized_resource(resource) {
            if may_be_clamped || target_has_active_mip_clamp(real.as_raw() as usize) {
                out.push((dst, resource, real, desc));
            }
            continue;
        }
        if !may_be_clamped && !target_has_active_mip_clamp(resource) {
            continue;
        }
        // Acquire a strong owner under `TRACKED_SRV_LIFETIMES -> TRACKED_SRVS` so final Release of
        // `resource` is strictly excluded while cloning from its raw pointer.
        let real_opt = {
            let _lifetime = TRACKED_SRV_LIFETIMES.lock().unwrap();
            let still_live = TRACKED_SRVS
                .lock()
                .unwrap()
                .as_ref()
                .and_then(|t| t.staging_by_slot.get(&src_slot))
                .is_some_and(|e| e.resource == resource);
            if still_live {
                let raw = resource as *mut std::ffi::c_void;
                unsafe { ID3D12Resource::from_raw_borrowed(&raw).cloned() }
            } else {
                None
            }
        };
        if let Some(real) = real_opt {
            out.push((dst, resource, real, desc));
        }
    }
    out
}

/// The copies `untracked_deferred_copies` found get a view of the real resource: the texture
/// materializes now (`MaterializeWhy::DescriptorCopy`). The title is writing those slots in this
/// call, so no GPU work of its reads them.
pub(in crate::hle::d3d12x) unsafe fn rebind_deferred_copies(dev: &ID3D12Device, copies: Vec<(u64, usize, Option<D3D12_SHADER_RESOURCE_VIEW_DESC>)>) {
    for (pc_srv, placeholder, mut desc) in copies {
        mark_untracked_srv(placeholder);
        dead_textures::pin(placeholder);
        if let Some(real) = materialize_deferred(placeholder, false, MaterializeWhy::DescriptorCopy) {
            mark_untracked_srv(real.as_raw() as usize);
            if let Some(clamped) = clamp_srv_for_trimmed_target(
                real.as_raw() as usize,
                desc.as_ref(),
                || Some(real.GetDesc()),
            ) {
                desc = Some(clamped);
            }
            super::super::real::native_create_srv(dev, real.as_raw(), desc.as_ref(), pc_srv);
        }
    }
}

pub(in crate::hle::d3d12x) fn forget_srv_heap(generation: u64) {
    if !srv_tracking_enabled() {
        return;
    }
    let _write = lock_tracked_srv_write();
    if let Some(tracked) = TRACKED_SRVS.lock().unwrap().as_mut() {
        let deltas = tracked.forget_heap_with_deltas(generation);
        STAGING_SRV_COUNT.store(tracked.staging_by_slot.len(), std::sync::atomic::Ordering::Release);
        super::super::real::view_at_apply_srv_effects(&deltas, &[]);
    };
}

/// Remove candidates for a descriptor heap that reached final native `Release`, while the heap
/// lifetime gate still excludes snapshots. Do not take `TRACKED_SRV_WRITES`: a descriptor hook
/// may hold it across a driver call which reenters a temporary heap Release.
pub(in crate::hle::d3d12x) fn forget_srv_heap_after_release(
    generation: u64, lifetime: Option<&super::super::console_heap::HeapLifetimeGuard>,
) {
    debug_assert!(!srv_tracking_enabled() || lifetime.is_some());
    if lifetime.is_some() {
        if let Some(tracked) = TRACKED_SRVS.lock().unwrap().as_mut() {
            let deltas = tracked.forget_heap_with_deltas(generation);
            STAGING_SRV_COUNT.store(tracked.staging_by_slot.len(), std::sync::atomic::Ordering::Release);
            super::super::real::view_at_apply_srv_effects(&deltas, &[]);
        }
    }
}

pub(super) fn forget_tracked_srvs_locked(resource: usize) {
    clear_untracked_srv(resource);
    if let Some(tracked) = TRACKED_SRVS.lock().unwrap().as_mut() {
        let delta = tracked.forget_resource_with_delta(resource);
        STAGING_SRV_COUNT.store(tracked.staging_by_slot.len(), std::sync::atomic::Ordering::Release);
        if delta != 0 {
            super::super::real::view_at_apply_srv_effects(&[(resource, delta)], &[]);
        }
    }
}

#[cfg(test)]
pub(super) fn forget_tracked_srvs(resource: usize) {
    if !srv_tracking_enabled() {
        return;
    }
    let _write = lock_tracked_srv_write();
    forget_tracked_srvs_locked(resource);
}

/// Clone an owner for one exact tracked resource while final `Release` is excluded. The tracker
/// mutex makes the snapshot coherent; this does not take the descriptor-write gate. A later
/// mutator must take that gate and revalidate the logical generation, as well as lease the exact
/// heap generation, before using `pc_srv` or `shared_srv`.
#[allow(dead_code)] // consumed by the later descriptor-rewrite stage
pub(super) fn lease_tracked_srv_resource(slot: SrvSlot, generation: u64) -> Option<(TrackedSrv, ID3D12Resource, super::super::console_heap::ViewSlotLease)> {
    let (entry, resource) = lease_tracked_srv_resource_with(slot, generation, |resource| {
        let raw = resource as *mut std::ffi::c_void;
        unsafe { ID3D12Resource::from_raw_borrowed(&raw).cloned() }
    })?;
    let heap = super::super::console_heap::lease_view_slot(
        slot.heap_generation, slot.slot, entry.pc_srv, entry.shared_srv, entry.index,
    )?;
    Some((entry, resource, heap))
}

pub(super) fn lease_tracked_srv_resource_with<T>(
    slot: SrvSlot, generation: u64, lease: impl FnOnce(usize) -> Option<T>,
) -> Option<(TrackedSrv, T)> {
    if !srv_tracking_enabled() {
        return None;
    }
    let _lifetime = TRACKED_SRV_LIFETIMES.lock().unwrap();
    let entry = TRACKED_SRVS
        .lock()
        .unwrap()
        .as_ref()?
        .by_slot
        .get(&slot)
        .copied()
        .filter(|entry| entry.generation == generation)?;
    let owner = lease(entry.resource)?;
    Some((entry, owner))
}

/// Execute one point-in-time mutation of an exact tracked SRV generation. Queue quiescence is
/// held outermost so no new shared-view submission can cross the mutation. Strong resource and
/// heap owners are acquired before `WRITE`, then the tracker generation and all eight console
/// words are revalidated immediately before `mutate` runs. The tracker mutex is not held across
/// `mutate`; `WRITE` is, so the closure must call only unhooked descriptor operations and must not
/// submit work or reserve another shared-view epoch.
///
/// Title code can write console descriptor memory without using a hook. Such a write can race
/// after the point-in-time word check, so this primitive deliberately promises no stronger
/// atomicity than the title's descriptor-lifetime rules. A mismatch fails closed and forgets only
/// the stale generation. Strong owners are dropped after `WRITE` and the tracker lock are gone.
#[allow(dead_code)] // consumed by the later descriptor-rewrite policy
fn with_exact_tracked_srv_mutation<T>(
    slot: SrvSlot,
    generation: u64,
    mutate: impl FnOnce(&TrackedSrv, &ID3D12Resource, &super::super::console_heap::ViewSlotLease) -> T,
) -> Option<T> {
    with_exact_tracked_srv_mutation_on(
        slot,
        generation,
        lease_tracked_srv_resource,
        |slot| super::super::console_heap::exact_view_slot_words(slot.heap_generation, slot.slot),
        mutate,
    )
}

pub(super) fn with_exact_tracked_srv_mutation_on<T, Resource, Heap>(
    slot: SrvSlot,
    generation: u64,
    lease: impl FnOnce(SrvSlot, u64) -> Option<(TrackedSrv, Resource, Heap)>,
    observe_words: impl FnOnce(SrvSlot) -> Option<[u32; 8]>,
    mutate: impl FnOnce(&TrackedSrv, &Resource, &Heap) -> T,
) -> Option<T> {
    with_quiescent_shared_view_heap(|| {
        let (snapshot, resource, heap) = lease(slot, generation)?;
        let result = {
            let _write = lock_tracked_srv_write()?;
            let valid = {
                let mut tracked = TRACKED_SRVS.lock().unwrap();
                let current = tracked.as_mut()?.by_slot.get(&slot).copied()?;
                if current.generation != generation {
                    return None;
                }
                // This is TRACKED_SRVS -> HEAPS. Final heap cleanup drops HEAPS before taking
                // TRACKED_SRVS, and descriptor-hook lookups also take them sequentially, so there
                // is no nested inverse while the exact words are observed.
                if observe_words(slot) != Some(current.words) {
                    tracked.as_mut()?.remove_slot(&slot);
                    mark_untracked_srv(current.resource);
                    super::super::real::view_at_apply_srv_effects(
                        &[(current.resource, -1)],
                        &[(current.resource, super::super::real::ViewAtPinFlags::RAW_OVERWRITE)],
                    );
                    return None;
                }
                // The generation identifies the complete immutable tracker snapshot. Drop this
                // mutex before the supplied operation; WRITE keeps hooked mutations excluded.
                current
            };
            debug_assert_eq!(valid.generation, snapshot.generation);
            Some(mutate(&valid, &resource, &heap))
        };
        // `resource` and `heap` drop here, after the tracker and WRITE guards above.
        result
    })
    .flatten()
}

/// One exact tracked descriptor and the native owners which make its resource and heap safe to
/// use during a batch mutation.
#[allow(dead_code)] // consumed by the later descriptor-rewrite policy
pub(super) struct ExactSrvMutation<'a, Resource, Heap> {
    pub(super) slot: SrvSlot,
    pub(super) entry: TrackedSrv,
    pub(super) resource: &'a Resource,
    pub(super) heap: &'a Heap,
}

/// Execute one point-in-time mutation of a batch of tracked SRV generations. One quiescent epoch
/// and one descriptor-write exclusion cover the whole batch; missing leases and stale candidates
/// fail closed independently, in the caller's deterministic order. The operation is not called if
/// no candidate survives revalidation. The supplied operation has the same restrictions as
/// `with_exact_tracked_srv_mutation`: it must use only unhooked descriptor operations and must not
/// submit work or reserve another shared-view epoch.
///
/// Raw title descriptor writes remain outside UCL's exclusion. All eight words are observed under
/// `WRITE` immediately before the operation, but title code can still race after that point; a
/// future policy must obey the title's descriptor-lifetime rules.
#[allow(dead_code)] // consumed by the later descriptor-rewrite policy
fn with_exact_tracked_srv_mutations<T>(
    candidates: &[(SrvSlot, u64)],
    mutate: impl FnOnce(&[ExactSrvMutation<'_, ID3D12Resource, super::super::console_heap::ViewSlotLease>]) -> T,
) -> Option<T> {
    with_exact_tracked_srv_mutations_on(
        candidates,
        lease_tracked_srv_resource,
        |slots| super::super::console_heap::view_slot_words(slots),
        mutate,
    )
}

pub(super) fn run_exact_tracked_srv_mutations_locked<T, Resource, Heap>(
    candidates: Vec<(SrvSlot, u64)>,
    lease: impl FnMut(SrvSlot, u64) -> Option<(TrackedSrv, Resource, Heap)>,
    observe_words: impl FnOnce(&[(u64, u32)]) -> Vec<Option<[u32; 8]>>,
    remove_after: bool,
    mutate: impl FnOnce(&[ExactSrvMutation<Resource, Heap>]) -> T,
) -> Option<T> {
    run_exact_tracked_srv_mutations_locked_keeping(
        candidates,
        lease,
        observe_words,
        remove_after,
        |valid, _keep| mutate(valid),
    )
}

pub(super) fn run_exact_tracked_srv_mutations_locked_keeping<T, Resource, Heap>(
    candidates: Vec<(SrvSlot, u64)>,
    mut lease: impl FnMut(SrvSlot, u64) -> Option<(TrackedSrv, Resource, Heap)>,
    observe_words: impl FnOnce(&[(u64, u32)]) -> Vec<Option<[u32; 8]>>,
    remove_after: bool,
    mutate: impl FnOnce(&[ExactSrvMutation<Resource, Heap>], &mut HashSet<(SrvSlot, u64)>) -> T,
) -> Option<T> {
    let leased: Vec<_> = candidates
        .into_iter()
        .filter_map(|(slot, generation)| lease(slot, generation).map(|(snapshot, resource, heap)| {
            (slot, generation, snapshot, resource, heap)
        }))
        .collect();
    if leased.is_empty() {
        return None;
    }
    let slots: Vec<_> = leased.iter().map(|(slot, ..)| (slot.heap_generation, slot.slot)).collect();

    // `leased` owns every native object and was declared before `write`: unwind therefore
    // drops the later-declared guard first, even for candidates rejected below.
    let mut valid = Vec::with_capacity(leased.len());
    let write = lock_tracked_srv_write()?;
    let observed = observe_words(&slots);
    let mut validated = Vec::with_capacity(leased.len());
    {
        let mut tracked = TRACKED_SRVS.lock().unwrap();
        let tracked = tracked.as_mut()?;
        let mut raw_deltas: HashMap<usize, isize> = HashMap::new();
        let mut raw_pins: Vec<(usize, super::super::real::ViewAtPinFlags)> = Vec::new();
        for (i, (slot, generation, snapshot, ..)) in leased.iter().enumerate() {
            let Some(current) = tracked.by_slot.get(slot).copied() else {
                validated.push(None);
                continue;
            };
            if current.generation != *generation {
                validated.push(None);
                continue;
            }
            let words = observed.get(i).copied().flatten();
            if words != Some(current.words) {
                // `current` was read under this mutex and still names the requested exact
                // generation, so removal cannot erase a concurrent replacement.
                tracked.remove_slot(slot);
                *raw_deltas.entry(current.resource).or_insert(0) -= 1;
                raw_pins.push((current.resource, super::super::real::ViewAtPinFlags::RAW_OVERWRITE));
                validated.push(None);
                continue;
            }
            debug_assert_eq!(snapshot.generation, current.generation);
            validated.push(Some(current));
        }
        if !raw_pins.is_empty() {
            for &(res, _) in &raw_pins {
                mark_untracked_srv(res);
            }
            let deltas: Vec<(usize, isize)> = raw_deltas.into_iter().filter(|&(_, d)| d != 0).collect();
            super::super::real::view_at_apply_srv_effects(&deltas, &raw_pins);
        }
    }
    let mut rewritten_slots = Vec::new();
    for ((slot, _, _, resource, heap), entry) in leased.iter().zip(validated) {
        if let Some(entry) = entry {
            if remove_after && !super::super::real::view_at_tracks_srvs(entry.resource) {
                rewritten_slots.push((*slot, entry.generation));
            }
            valid.push(ExactSrvMutation { slot: *slot, entry, resource, heap });
        }
    }
    if valid.is_empty() {
        drop(write);
        drop(valid);
        drop(leased);
        return None;
    }
    let mut keep_slots: HashSet<(SrvSlot, u64)> = HashSet::new();
    let result = mutate(&valid, &mut keep_slots);
    if remove_after && !rewritten_slots.is_empty() {
        if let Some(tracked) = TRACKED_SRVS.lock().unwrap().as_mut() {
            for (slot, generation) in rewritten_slots {
                if keep_slots.contains(&(slot, generation)) {
                    continue;
                }
                if tracked.by_slot.get(&slot).is_some_and(|cur| cur.generation == generation) {
                    if let Some(removed) = tracked.remove_slot(&slot) {
                        // `rewritten_slots` excluded every view-at resource above while `leased`
                        // and `WRITE` keep it live and unchanging, so `MADE` needs no lock here.
                        debug_assert!(!super::super::real::view_at_tracks_srvs(removed.resource));
                    }
                }
            }
        }
    }
    drop(write);
    drop(valid);
    drop(leased);
    Some(result)
}

pub(super) fn with_exact_tracked_srv_mutations_on<T, Resource, Heap>(
    candidates: &[(SrvSlot, u64)],
    lease: impl FnMut(SrvSlot, u64) -> Option<(TrackedSrv, Resource, Heap)>,
    observe_words: impl FnOnce(&[(u64, u32)]) -> Vec<Option<[u32; 8]>>,
    mutate: impl FnOnce(&[ExactSrvMutation<Resource, Heap>]) -> T,
) -> Option<T> {
    if !srv_tracking_enabled() {
        return None;
    }
    let mut seen = HashSet::new();
    let candidates: Vec<_> = candidates.iter().copied().filter(|candidate| seen.insert(*candidate)).collect();
    if candidates.is_empty() {
        return None;
    }
    with_quiescent_shared_view_heap(|| {
        run_exact_tracked_srv_mutations_locked(candidates, lease, observe_words, false, mutate)
    })
    .flatten()
}

/// Truly read-only snapshot of live tracked SRVs (`rev#4207` d): reads `console_heap::view_slot_words`
/// outside `TRACKED_SRVS` and filters entries whose ABI words still match, WITHOUT removing slots,
/// marking resources untracked, or pinning textures.
pub(super) fn read_only_tracked_srvs() -> Vec<(SrvSlot, TrackedSrv)> {
    if !srv_tracking_enabled() {
        return Vec::new();
    }
    let snap: Vec<(SrvSlot, TrackedSrv)> = TRACKED_SRVS
        .lock()
        .unwrap()
        .as_ref()
        .map(|tracked| tracked.by_slot.iter().map(|(&slot, &entry)| (slot, entry)).collect())
        .unwrap_or_default();
    if snap.is_empty() {
        return Vec::new();
    }
    let slots: Vec<_> = snap.iter().map(|(slot, _)| (slot.heap_generation, slot.slot)).collect();
    let words = super::super::console_heap::view_slot_words(&slots);
    snap.into_iter()
        .zip(words)
        .filter_map(|((slot, entry), observed)| (observed == Some(entry.words)).then_some((slot, entry)))
        .collect()
}

/// An exact, on-demand snapshot for a future residency consumer. It is deliberately not on the
/// submit path: scanning every live SRV there would turn descriptor count into foreground cost.
/// A consumer must still capture descriptor generations with recorded lists and queue fences;
/// title code can raw-write descriptor memory immediately after this point-in-time snapshot.
#[allow(dead_code)]
pub(super) fn reconciled_tracked_srvs() -> Vec<(SrvSlot, TrackedSrv)> {
    if !srv_tracking_enabled() {
        return Vec::new();
    }
    let candidates: Vec<_> = TRACKED_SRVS
        .lock()
        .unwrap()
        .as_ref()
        .map(|tracked| tracked.by_slot.iter().map(|(&slot, entry)| (slot, entry.generation)).collect())
        .unwrap_or_default();
    let slots: Vec<_> = candidates.iter().map(|(slot, _)| (slot.heap_generation, slot.slot)).collect();
    let words = super::super::console_heap::view_slot_words(&slots);
    let observed: Vec<_> = candidates
        .into_iter()
        .zip(words)
        .map(|((slot, generation), words)| (slot, generation, words))
        .collect();
    let mut guard = TRACKED_SRVS.lock().unwrap();
    let Some(tracked) = guard.as_mut() else { return Vec::new() };
    let (snapshot, deltas, raw_pins) = tracked.reconcile_observed_with_effects(&observed);
    for &r in &raw_pins {
        mark_untracked_srv(r);
    }
    let pins: Vec<_> = raw_pins
        .into_iter()
        .map(|r| (r, super::super::real::ViewAtPinFlags::RAW_OVERWRITE))
        .collect();
    super::super::real::view_at_apply_srv_effects(&deltas, &pins);
    snapshot
}

#[cfg(test)]
mod staging_srv_tests {
    #![cfg(feature = "t-d3d12x-vram")]
    use super::*;

    fn test_console_slot(generation: u64, k: u32, shared_srv: u64) -> crate::hle::d3d12x::console_heap::Slot {
        crate::hle::d3d12x::console_heap::Slot {
            generation,
            at: 0,
            index: if shared_srv != 0 { 2 * k } else { 0 },
            pc_srv: 0x1000 + u64::from(k) * 0x20,
            pc_uav: 0x1010 + u64::from(k) * 0x20,
            pc_gpu_uav: 0,
            sampler: false,
            shared_srv,
            k,
            remaining: 16,
        }
    }

    fn tex2d_srv_desc() -> D3D12_SHADER_RESOURCE_VIEW_DESC {
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 6,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        }
    }

    #[test]
    fn staging_to_shared_copy_registers_tracked_srv_and_applies_active_refused_mip_clamp() {
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_tracking = SRV_TRACKING_FOR_TEST.swap(true, std::sync::atomic::Ordering::Relaxed);
        let prev_tracked = TRACKED_SRVS.lock().unwrap().take();
        let prev_staging_cnt = STAGING_SRV_COUNT.swap(0, std::sync::atomic::Ordering::AcqRel);

        #[repr(C)]
        struct FakeTex {
            #[allow(dead_code)]
            vt: *const usize,
            refs: std::sync::atomic::AtomicUsize,
        }
        unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
            (*(this as *const FakeTex)).refs.fetch_add(1, std::sync::atomic::Ordering::SeqCst) as u32 + 1
        }
        unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
            ((*(this as *const FakeTex)).refs.fetch_sub(1, std::sync::atomic::Ordering::SeqCst) - 1) as u32
        }
        let mut vt = Box::new([0usize; 16]);
        vt[1] = fake_add_ref as usize;
        vt[2] = fake_release as usize;
        let tex_obj = Box::new(FakeTex {
            vt: vt.as_ptr(),
            refs: std::sync::atomic::AtomicUsize::new(1),
        });
        let tex_raw = &*tex_obj as *const FakeTex as usize;
        let base_desc = tex2d_srv_desc();
        let words_a = [0x1111_2222; 8];
        let words_dst = [0x3333_4444; 8];

        // Register a fake lazy-level target in `PAGES` with `refused_min_mip = 0` initially,
        // matching a texture whose staging SRV was created before VRAM budget refused fine mips.
        let _pages_guard = unsafe { register_test_page_target_for_unaliased(tex_raw, 0x7E57_6100_0000, 1) };
        {
            let mut g = lock_pages();
            for p in g.values_mut().flatten() {
                if let Some(t) = p.targets.get_mut(&tex_raw) {
                    let mut lv = Levels::new(&[(0, 16), (16, 4), (20, 1)], Some((21, 1)), 22, 6).unwrap();
                    lv.groups[2].3 = true;
                    lv.groups[3].3 = true;
                    t.levels = Some(lv);
                }
            }
        }
        PLACED_TEXTURES.insert(tex_raw, ());

        let staging_a = test_console_slot(910, 0, 0);
        let staging_b = test_console_slot(910, 1, 0);
        let shared_dst = test_console_slot(911, 4, 0x5000);

        // 1. Create unclamped SRV in CPU staging heap (`shared_srv == 0`).
        assert!(!track_srv_with_lease(0xDEAD, tex_raw, &staging_a, Some(base_desc), words_a, false, false));
        assert_eq!(STAGING_SRV_COUNT.load(std::sync::atomic::Ordering::Acquire), 1);
        {
            let g = TRACKED_SRVS.lock().unwrap();
            let tr = g.as_ref().unwrap();
            assert!(!tr.by_slot.contains_key(&SrvSlot::of(&staging_a)));
            assert!(tr.staging_by_slot.contains_key(&SrvSlot::of(&staging_a)));
            tr.assert_reverse_indices_consistent();
        }

        // 2. Staging -> staging copy propagates metadata; overwrite clears the old staging slot.
        copy_tracked_srvs(0xDEAD, &[(staging_a, staging_b, words_a, words_a)]);
        assert_eq!(STAGING_SRV_COUNT.load(std::sync::atomic::Ordering::Acquire), 2);
        clear_tracked_srv(&staging_a);
        assert_eq!(STAGING_SRV_COUNT.load(std::sync::atomic::Ordering::Acquire), 1);

        // 3. Budget later refuses mips 0..2 (`refused_min_mip = 2`) while coarse mips 2..6 stay mapped.
        {
            let mut g = lock_pages();
            for p in g.values_mut().flatten() {
                if let Some(t) = p.targets.get_mut(&tex_raw) {
                    let lv = t.levels.as_mut().unwrap();
                    assert!(lv.set_refused_min_mip(2));
                }
            }
        }

        // 4. `CopyDescriptors` copies staging_b -> shader-visible shared_dst:
        //    - `materialized_shared_deferred_copies` flags `(shared_dst, tex_raw, real_res, base_desc)`
        //      so `copy_console_slots` clamps immediately with `clamp_srv_for_trimmed_target_status`;
        //    - `copy_tracked_srvs` promotes `shared_dst` into `TRACKED_SRVS::by_slot` with unclamped
        //      `base_desc` so later unclamping restores `ResourceMinLODClamp = 0.0`.
        let copies = [(staging_b, shared_dst, words_a, words_dst)];
        let direct = materialized_shared_deferred_copies(&copies);
        assert_eq!(direct.len(), 1, "staging -> shared copy of clamped target must trigger immediate re-create");
        assert_eq!(direct[0].0.generation, shared_dst.generation);
        assert_eq!(direct[0].0.k, shared_dst.k);
        assert_eq!(direct[0].1, tex_raw);
        assert_eq!(direct[0].2.as_raw() as usize, tex_raw);

        let (clamped, refused_clamped) =
            clamp_srv_for_trimmed_target_status(direct[0].2.as_raw() as usize, direct[0].3.as_ref(), || None);
        assert!(refused_clamped, "active refused_min_mip must mark refused_clamped");
        let clamped_desc = clamped.expect("clamped SRV desc");
        assert_eq!(unsafe { clamped_desc.Anonymous.Texture2D.ResourceMinLODClamp }, 2.0);
        drop(direct);

        copy_tracked_srvs(0xDEAD, &copies);
        assert!(is_srv_tracked_for_test(&shared_dst), "shared dst must now be tracked in TRACKED_SRVS");
        {
            let g = TRACKED_SRVS.lock().unwrap();
            let tr = g.as_ref().unwrap();
            let tracked = tr.by_slot.get(&SrvSlot::of(&shared_dst)).expect("promoted shared entry");
            assert_eq!(tracked.device, 0xDEAD);
            assert_eq!(tracked.resource, tex_raw);
            assert_eq!(unsafe { tracked.desc.unwrap().Anonymous.Texture2D.ResourceMinLODClamp }, 0.0);
            tr.assert_reverse_indices_consistent();
        }

        // 5. Heap destroy cleans up staging metadata cleanly.
        forget_srv_heap(staging_b.generation);
        assert_eq!(STAGING_SRV_COUNT.load(std::sync::atomic::Ordering::Acquire), 0);
        assert!(is_srv_tracked_for_test(&shared_dst), "destroying staging heap must not remove shared dst");
        forget_srv_heap(shared_dst.generation);
        assert!(!is_srv_tracked_for_test(&shared_dst));

        // Clean up test target + global counters.
        {
            let mut g = lock_pages();
            for p in g.values_mut().flatten() {
                if let Some(t) = p.targets.get_mut(&tex_raw) {
                    if let Some(lv) = t.levels.as_mut() {
                        let _ = lv.set_refused_min_mip(0);
                    }
                }
            }
        }
        PLACED_TEXTURES.remove(tex_raw);
        clear_untracked_srv(tex_raw);
        *TRACKED_SRVS.lock().unwrap() = prev_tracked;
        STAGING_SRV_COUNT.store(prev_staging_cnt, std::sync::atomic::Ordering::Release);
        SRV_TRACKING_FOR_TEST.store(prev_tracking, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(tex_obj.refs.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}

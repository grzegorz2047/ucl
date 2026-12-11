//! The record of each build whose native pipeline was evicted, until it is there again or released.
use super::*;

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct LedgerNativeGeneration {
    pub(super) id: u64,
    pub(super) identity: usize,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum EvictedBuildState {
    Reserved,
    Evicted,
    RehydrateQueued,
    Restored,
    Released,
    Poisoned,
}

impl EvictedBuildState {
    pub(super) fn terminal(self) -> bool {
        matches!(self, Self::Restored | Self::Released | Self::Poisoned)
    }
}

#[allow(dead_code)]
#[derive(Clone)]
pub(super) struct EvictedBuildToken {
    pub(super) ledger_generation: u64,
    pub(super) ledger_instance: u64,
    pub(super) slot: usize,
    pub(super) slot_generation: u64,
    serial: u64,
    pub(super) build: Weak<Build>,
    pub(super) native: LedgerNativeGeneration,
}

impl EvictedBuildToken {
    pub(super) fn exact(&self, other: &Self) -> bool {
        self.ledger_generation == other.ledger_generation
            && self.ledger_instance == other.ledger_instance
            && self.slot == other.slot
            && self.slot_generation == other.slot_generation
            && self.serial == other.serial
            && Weak::ptr_eq(&self.build, &other.build)
            && self.native == other.native
    }

    fn belongs_to(&self, build: &Build) -> bool {
        std::ptr::eq(self.build.as_ptr(), build)
    }
}

#[allow(dead_code)]
impl Build {
    pub(super) fn eviction_token(&self) -> Option<EvictedBuildToken> {
        self.eviction.lock().unwrap().clone()
    }

    pub(super) fn install_eviction_token(&self, token: &EvictedBuildToken) -> bool {
        if !token.belongs_to(self) {
            return false;
        }
        let mut installed = self.eviction.lock().unwrap();
        if installed.is_some() {
            return false;
        }
        *installed = Some(token.clone());
        true
    }

    pub(super) fn clear_eviction_token(&self, token: &EvictedBuildToken) -> bool {
        let mut installed = self.eviction.lock().unwrap();
        if installed.as_ref().is_none_or(|current| !current.exact(token)) {
            return false;
        }
        *installed = None;
        true
    }
}

struct EvictedBuildEntry {
    token: EvictedBuildToken,
    state: EvictedBuildState,
}

pub(super) struct EvictedBuildSlot {
    pub(super) generation: u64,
    entry: Option<EvictedBuildEntry>,
}

pub(super) struct EvictedBuildLedgerInner {
    pub(super) serial: u64,
    pub(super) exhausted: bool,
    pub(super) slots: Box<[EvictedBuildSlot]>,
}

/// A future eviction path must reserve and arm one exact record before detaching native owners.
/// This remains private and unconstructed; snapshots contain only weak identities and hold no
/// ledger lock while a later pressure worker inspects Build or D3D state.
#[allow(dead_code)]
pub(super) struct EvictedBuildLedger<const N: usize> {
    generation: u64,
    instance: u64,
    pub(super) inner: Mutex<EvictedBuildLedgerInner>,
}

#[allow(dead_code)]
#[derive(Clone)]
pub(super) struct EvictedBuildRecord {
    pub(super) token: EvictedBuildToken,
    pub(super) state: EvictedBuildState,
}

static NEXT_EVICTED_LEDGER_INSTANCE: AtomicU64 = AtomicU64::new(1);

pub(super) fn allocate_evicted_ledger_instance(counter: &AtomicU64) -> Option<u64> {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        let next = current.checked_add(1)?;
        match counter.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some(current),
            Err(actual) => current = actual,
        }
    }
}

#[allow(dead_code)]
impl<const N: usize> EvictedBuildLedger<N> {
    pub(super) fn new(generation: u64) -> Option<Self> {
        if N == 0 || generation == 0 {
            return None;
        }
        let instance = allocate_evicted_ledger_instance(&NEXT_EVICTED_LEDGER_INSTANCE)?;
        Some(Self {
            generation,
            instance,
            inner: Mutex::new(EvictedBuildLedgerInner {
                serial: 0,
                exhausted: false,
                slots: (0..N)
                    .map(|_| EvictedBuildSlot { generation: 0, entry: None })
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            }),
        })
    }

    pub(super) fn reserve<'a>(
        &'a self, build: &Arc<Build>, native: LedgerNativeGeneration,
    ) -> Option<EvictedBuildReservation<'a, N>> {
        let mut inner = self.inner.lock().unwrap();
        if inner.exhausted {
            return None;
        }
        let slot = inner.slots.iter().position(|slot| slot.entry.is_none())?;
        let Some(serial) = inner.serial.checked_add(1) else {
            inner.exhausted = true;
            return None;
        };
        let Some(slot_generation) = inner.slots[slot].generation.checked_add(1) else {
            inner.exhausted = true;
            return None;
        };
        let token = EvictedBuildToken {
            ledger_generation: self.generation,
            ledger_instance: self.instance,
            slot,
            slot_generation,
            serial,
            build: Arc::downgrade(build),
            native,
        };
        inner.serial = serial;
        inner.slots[slot].generation = slot_generation;
        inner.slots[slot].entry = Some(EvictedBuildEntry { token: token.clone(), state: EvictedBuildState::Reserved });
        Some(EvictedBuildReservation { ledger: self, token, armed: false })
    }

    fn set_state(&self, token: &EvictedBuildToken, from: EvictedBuildState, to: EvictedBuildState) -> bool {
        let mut inner = self.inner.lock().unwrap();
        let Some(entry) = inner.slots.get_mut(token.slot).and_then(|slot| slot.entry.as_mut()) else { return false };
        if entry.state != from || !entry.token.exact(token) {
            return false;
        }
        entry.state = to;
        true
    }

    pub(super) fn rehydrate_queued(&self, token: &EvictedBuildToken) -> bool {
        self.set_state(token, EvictedBuildState::Evicted, EvictedBuildState::RehydrateQueued)
    }

    pub(super) fn rehydrate_retry(&self, token: &EvictedBuildToken) -> bool {
        self.set_state(token, EvictedBuildState::RehydrateQueued, EvictedBuildState::Evicted)
    }

    pub(super) fn state(&self, token: &EvictedBuildToken) -> Option<EvictedBuildState> {
        let inner = self.inner.lock().unwrap();
        let entry = inner.slots.get(token.slot)?.entry.as_ref()?;
        entry.token.exact(token).then_some(entry.state)
    }

    pub(super) fn finish(&self, token: &EvictedBuildToken, terminal: EvictedBuildState) -> bool {
        let mut inner = self.inner.lock().unwrap();
        let Some(entry) = inner.slots.get_mut(token.slot).and_then(|slot| slot.entry.as_mut()) else { return false };
        if !entry.token.exact(token) {
            return false;
        }
        let allowed = match terminal {
            EvictedBuildState::Restored => entry.state == EvictedBuildState::RehydrateQueued,
            EvictedBuildState::Released | EvictedBuildState::Poisoned => {
                matches!(entry.state, EvictedBuildState::Evicted | EvictedBuildState::RehydrateQueued)
            }
            _ => false,
        };
        if !allowed { return false }
        entry.state = terminal;
        true
    }

    pub(super) fn retire(&self, token: &EvictedBuildToken) -> bool {
        let mut inner = self.inner.lock().unwrap();
        let Some(slot) = inner.slots.get_mut(token.slot) else { return false };
        if slot.entry.as_ref().is_none_or(|entry| !entry.state.terminal() || !entry.token.exact(token)) {
            return false;
        }
        slot.entry = None;
        true
    }

    pub(super) fn records(&self, limit: usize) -> Vec<EvictedBuildRecord> {
        let mut inner = self.inner.lock().unwrap();
        let mut records = Vec::new();
        for slot in &mut inner.slots {
            let Some(entry) = slot.entry.as_mut() else { continue };
            if !entry.state.terminal() && entry.token.build.strong_count() == 0 {
                entry.state = EvictedBuildState::Released;
            }
            if records.len() == limit {
                break;
            }
            records.push(EvictedBuildRecord { token: entry.token.clone(), state: entry.state });
        }
        records
    }
}

#[allow(dead_code)]
pub(super) struct EvictedBuildReservation<'a, const N: usize> {
    ledger: &'a EvictedBuildLedger<N>,
    token: EvictedBuildToken,
    armed: bool,
}

#[allow(dead_code)]
impl<const N: usize> EvictedBuildReservation<'_, N> {
    /// Arm before native detachment. From this point, dropping either this guard or its returned
    /// token cannot erase the fail-closed record; a failed detach must finish it as Poisoned.
    pub(super) fn arm_detach(mut self) -> Option<EvictedBuildToken> {
        if !self.ledger.set_state(&self.token, EvictedBuildState::Reserved, EvictedBuildState::Evicted) {
            return None;
        }
        self.armed = true;
        Some(self.token.clone())
    }
}

impl<const N: usize> Drop for EvictedBuildReservation<'_, N> {
    fn drop(&mut self) {
        if !self.armed {
            let mut inner = self.ledger.inner.lock().unwrap();
            if let Some(slot) = inner.slots.get_mut(self.token.slot) {
                if slot.entry.as_ref().is_some_and(|entry| {
                    entry.state == EvictedBuildState::Reserved && entry.token.exact(&self.token)
                }) {
                    slot.entry = None;
                }
            }
        }
    }
}

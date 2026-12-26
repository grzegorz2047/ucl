//! Upload work claims, frontier/batch ledgers, foreground wait tracking, and upload ring reservations.

use super::*;

/// Sources which can require one CPU page to be considered by a future immutable upload plan.
/// Multiple sources collapse into one page owner without losing why the page must be revisited.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct WorkReasons(pub(super) u8);

impl WorkReasons {
    pub(super) const ZERO: Self = Self(1);
    pub(super) const RETRY: Self = Self(2);
    pub(super) const DIRTY: Self = Self(4);

    pub(super) fn insert(&mut self, other: Self) { self.0 |= other.0; }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct WorkClaimToken {
    pub(super) state_generation: u64,
    pub(super) serial: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum WorkClaimResolution {
    Committed,
    Restored,
    AlreadyFinished,
    StaleGeneration,
}

pub(super) struct ClaimedWork {
    pub(super) token: WorkClaimToken,
    pub(super) pages: Vec<(usize, WorkReasons)>,
}

/// Inert foundation for splitting sparse planning from its serialized commit phase. Work added
/// while a page is owned stays journalled for a later claim; cancelling an older claim merges its
/// exact reasons back without rewinding or duplicating a newer claim. Tokens include the sparse
/// state generation, so a late completion from replaced state cannot modify the replacement.
#[allow(dead_code)]
pub(super) struct WorkClaimLedger {
    pub(super) state_generation: u64,
    pub(super) next_serial: u64,
    pub(super) available: BTreeMap<usize, WorkReasons>,
    pub(super) owners: BTreeMap<usize, u64>,
    pub(super) claims: BTreeMap<u64, Vec<(usize, WorkReasons)>>,
}

#[allow(dead_code)]
impl WorkClaimLedger {
    pub(super) fn new(state_generation: u64) -> Self {
        Self {
            state_generation,
            next_serial: 0,
            available: BTreeMap::new(),
            owners: BTreeMap::new(),
            claims: BTreeMap::new(),
        }
    }

    fn add_pages(&mut self, pages: impl IntoIterator<Item = usize>, reason: WorkReasons) {
        for page in pages {
            self.available.entry(page & !(PAGE - 1)).or_default().insert(reason);
        }
    }

    pub(super) fn add_zero_ranges(&mut self, ranges: &[(usize, usize)]) {
        for &(start, bytes) in ranges {
            if bytes == 0 {
                continue;
            }
            let end = start.saturating_add(bytes);
            let mut page = start & !(PAGE - 1);
            while page < end {
                self.available.entry(page).or_default().insert(WorkReasons::ZERO);
                let Some(next) = page.checked_add(PAGE) else { break };
                page = next;
            }
        }
    }

    pub(super) fn add_retry_pages(&mut self, pages: impl IntoIterator<Item = usize>) {
        self.add_pages(pages, WorkReasons::RETRY);
    }

    pub(super) fn add_dirty_pages(&mut self, pages: impl IntoIterator<Item = usize>) {
        self.add_pages(pages, WorkReasons::DIRTY);
    }

    /// Claim at most `limit` pages in address order. A page has one owner even when zero, retry,
    /// and fresh dirty work overlap; reasons added after this snapshot remain for the next claim.
    pub(super) fn claim(&mut self, limit: usize) -> Option<ClaimedWork> {
        if limit == 0 {
            return None;
        }
        let pages: Vec<_> = self.available
            .iter()
            .filter(|(page, _)| !self.owners.contains_key(page))
            .take(limit)
            .map(|(&page, &reasons)| (page, reasons))
            .collect();
        if pages.is_empty() {
            return None;
        }
        self.next_serial = self.next_serial.checked_add(1).expect("sparse work claim serial exhausted");
        let serial = self.next_serial;
        for &(page, _) in &pages {
            self.available.remove(&page);
            self.owners.insert(page, serial);
        }
        self.claims.insert(serial, pages.clone());
        Some(ClaimedWork {
            token: WorkClaimToken { state_generation: self.state_generation, serial },
            pages,
        })
    }

    pub(super) fn commit(&mut self, token: WorkClaimToken) -> WorkClaimResolution {
        self.finish(token, false)
    }

    pub(super) fn restore(&mut self, token: WorkClaimToken) -> WorkClaimResolution {
        self.finish(token, true)
    }

    pub(super) fn cancel(&mut self, token: WorkClaimToken) -> WorkClaimResolution {
        self.restore(token)
    }

    pub(super) fn finish(&mut self, token: WorkClaimToken, restore: bool) -> WorkClaimResolution {
        if token.state_generation != self.state_generation {
            return WorkClaimResolution::StaleGeneration;
        }
        let Some(pages) = self.claims.remove(&token.serial) else {
            return WorkClaimResolution::AlreadyFinished;
        };
        for (page, reasons) in pages {
            if self.owners.get(&page) != Some(&token.serial) {
                continue;
            }
            self.owners.remove(&page);
            if restore {
                self.available.entry(page).or_default().insert(reasons);
            }
        }
        if restore { WorkClaimResolution::Restored } else { WorkClaimResolution::Committed }
    }

    pub(super) fn replace_generation(&mut self, state_generation: u64) {
        self.state_generation = state_generation;
        self.available.clear();
        self.owners.clear();
        self.claims.clear();
    }
}

/// Identity of one future sparse batch while it crosses planning and queue acceptance. `lease`
/// changes on takeover, so an old owner cannot publish or discard the new owner's batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) struct ClaimFrontierToken {
    pub(super) state_generation: u64,
    pub(super) epoch: u64,
    pub(super) lease: u64,
    pub(super) owner: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ClaimFrontierState {
    Pending,
    Accepted,
    Receipted(u64),
    Obsolete,
}

#[allow(dead_code)]
pub(super) struct ClaimFrontierRecord {
    pub(super) lease: u64,
    pub(super) owner: u64,
    pub(super) state: ClaimFrontierState,
    prefix_fence: Option<u64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) enum ClaimFrontierAction {
    Ready { through: u64, required_fence: Option<u64> },
    Progress(ClaimFrontierToken),
    TakeOver(ClaimFrontierToken),
    WaitForReceipt(ClaimFrontierToken),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) enum ClaimFrontierError {
    StaleGeneration,
    UnknownEpoch,
    StaleToken,
    WrongState,
    Fence,
    Exhausted,
}

/// Inert coordination model for future asynchronous sparse planning. Every observed epoch remains
/// visible until it is receipted or explicitly consumed as obsolete; a foreground queue therefore
/// cannot mistake work owned by another planner for an empty journal. There are no callers yet.
#[allow(dead_code)]
pub(super) struct ClaimFrontier {
    pub(super) state_generation: u64,
    pub(super) next_epoch: u64,
    pub(super) next_lease: u64,
    pub(super) retired_through: u64,
    pub(super) records: BTreeMap<u64, ClaimFrontierRecord>,
}

#[allow(dead_code)]
impl ClaimFrontier {
    pub(super) fn new(state_generation: u64) -> Self {
        Self {
            state_generation,
            next_epoch: 0,
            next_lease: 0,
            retired_through: 0,
            records: BTreeMap::new(),
        }
    }

    pub(super) fn claim(&mut self, owner: u64) -> Result<ClaimFrontierToken, ClaimFrontierError> {
        let epoch = self.next_epoch.checked_add(1).ok_or(ClaimFrontierError::Exhausted)?;
        let lease = self.next_lease.checked_add(1).ok_or(ClaimFrontierError::Exhausted)?;
        let token = ClaimFrontierToken { state_generation: self.state_generation, epoch, lease, owner };
        self.records.insert(epoch, ClaimFrontierRecord {
            lease,
            owner,
            state: ClaimFrontierState::Pending,
            prefix_fence: None,
        });
        self.next_epoch = epoch;
        self.next_lease = lease;
        Ok(token)
    }

    pub(super) fn observe(
        &self, state_generation: u64, through: u64, requester: u64,
    ) -> Result<ClaimFrontierAction, ClaimFrontierError> {
        if state_generation != self.state_generation {
            return Err(ClaimFrontierError::StaleGeneration);
        }
        if through > self.next_epoch {
            return Err(ClaimFrontierError::UnknownEpoch);
        }
        if through <= self.retired_through {
            let required_fence = (through != 0)
                .then(|| self.records.get(&through).and_then(|record| record.prefix_fence))
                .flatten();
            return Ok(ClaimFrontierAction::Ready { through, required_fence });
        }
        let epoch = self.retired_through.checked_add(1).ok_or(ClaimFrontierError::Exhausted)?;
        let record = self.records.get(&epoch).ok_or(ClaimFrontierError::UnknownEpoch)?;
        let token = ClaimFrontierToken {
            state_generation: self.state_generation,
            epoch,
            lease: record.lease,
            owner: record.owner,
        };
        Ok(match record.state {
            ClaimFrontierState::Pending if record.owner == requester => ClaimFrontierAction::Progress(token),
            ClaimFrontierState::Pending => ClaimFrontierAction::TakeOver(token),
            ClaimFrontierState::Accepted => ClaimFrontierAction::WaitForReceipt(token),
            ClaimFrontierState::Receipted(_) | ClaimFrontierState::Obsolete => unreachable!("terminal frontier did not advance"),
        })
    }

    pub(super) fn take_over(
        &mut self, token: ClaimFrontierToken, owner: u64,
    ) -> Result<ClaimFrontierToken, ClaimFrontierError> {
        self.validate(token, ClaimFrontierState::Pending)?;
        let lease = self.next_lease.checked_add(1).ok_or(ClaimFrontierError::Exhausted)?;
        let record = self.records.get_mut(&token.epoch).unwrap();
        record.lease = lease;
        record.owner = owner;
        self.next_lease = lease;
        Ok(ClaimFrontierToken { state_generation: self.state_generation, epoch: token.epoch, lease, owner })
    }

    pub(super) fn accept(&mut self, token: ClaimFrontierToken) -> Result<(), ClaimFrontierError> {
        self.validate(token, ClaimFrontierState::Pending)?;
        self.records.get_mut(&token.epoch).unwrap().state = ClaimFrontierState::Accepted;
        Ok(())
    }

    pub(super) fn receipt(&mut self, token: ClaimFrontierToken, fence: u64) -> Result<(), ClaimFrontierError> {
        self.validate(token, ClaimFrontierState::Accepted)?;
        if fence == 0 {
            return Err(ClaimFrontierError::Fence);
        }
        self.records.get_mut(&token.epoch).unwrap().state = ClaimFrontierState::Receipted(fence);
        self.advance();
        Ok(())
    }

    pub(super) fn consume_obsolete(&mut self, token: ClaimFrontierToken) -> Result<(), ClaimFrontierError> {
        self.validate(token, ClaimFrontierState::Pending)?;
        self.records.get_mut(&token.epoch).unwrap().state = ClaimFrontierState::Obsolete;
        self.advance();
        Ok(())
    }

    pub(super) fn validate(
        &self, token: ClaimFrontierToken, expected: ClaimFrontierState,
    ) -> Result<(), ClaimFrontierError> {
        if token.state_generation != self.state_generation {
            return Err(ClaimFrontierError::StaleGeneration);
        }
        let record = self.records.get(&token.epoch).ok_or(ClaimFrontierError::StaleToken)?;
        if record.lease != token.lease || record.owner != token.owner {
            return Err(ClaimFrontierError::StaleToken);
        }
        if record.state != expected {
            return Err(ClaimFrontierError::WrongState);
        }
        Ok(())
    }

    pub(super) fn advance(&mut self) {
        let mut prefix_fence = if self.retired_through == 0 {
            0
        } else {
            self.records[&self.retired_through].prefix_fence.unwrap_or(0)
        };
        loop {
            let Some(next) = self.retired_through.checked_add(1) else { return };
            let Some(record) = self.records.get_mut(&next) else { return };
            match record.state {
                ClaimFrontierState::Receipted(fence) => prefix_fence = prefix_fence.max(fence),
                ClaimFrontierState::Obsolete => {}
                ClaimFrontierState::Pending | ClaimFrontierState::Accepted => return,
            }
            record.prefix_fence = (prefix_fence != 0).then_some(prefix_fence);
            self.retired_through = next;
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) enum SparseBatchError {
    StaleGeneration,
    Fence,
    Poisoned,
    Unsealed,
    Exhausted,
    Corrupt,
    Frontier(ClaimFrontierError),
}

/// One atomic owner for work claims and their visibility frontier. This remains inert: no live
/// sparse state, command list, queue or fence uses it yet. Keeping both ledgers under one mutex is
/// what makes a lease rotation revoke the old planner without restoring or duplicating its work.
#[allow(dead_code)]
pub(super) struct SparseBatchLedger {
    pub(super) work: WorkClaimLedger,
    pub(super) frontier: ClaimFrontier,
    pub(super) fence: Option<SparseFenceIdentity>,
    pub(super) bindings: BTreeMap<u64, WorkClaimToken>,
    pub(super) poisoned: bool,
}

#[allow(dead_code)]
impl SparseBatchLedger {
    pub(super) fn new(state_generation: u64) -> Self {
        Self {
            work: WorkClaimLedger::new(state_generation),
            frontier: ClaimFrontier::new(state_generation),
            fence: None,
            bindings: BTreeMap::new(),
            poisoned: false,
        }
    }

    pub(super) fn check(&self, state_generation: u64) -> Result<(), SparseBatchError> {
        if state_generation != self.work.state_generation {
            return Err(SparseBatchError::StaleGeneration);
        }
        if self.poisoned {
            return Err(SparseBatchError::Poisoned);
        }
        Ok(())
    }

    pub(super) fn seal(
        &mut self, state_generation: u64, owner: u64, limit: usize,
    ) -> Result<Option<(ClaimFrontierToken, Vec<(usize, WorkReasons)>)>, SparseBatchError> {
        self.check(state_generation)?;
        if self.work.next_serial == u64::MAX {
            return Err(SparseBatchError::Exhausted);
        }
        let Some(claimed) = self.work.claim(limit) else { return Ok(None) };
        let token = match self.frontier.claim(owner) {
            Ok(token) => token,
            Err(error) => {
                let _ = self.work.restore(claimed.token);
                return Err(SparseBatchError::Frontier(error));
            }
        };
        self.bindings.insert(token.epoch, claimed.token);
        Ok(Some((token, claimed.pages)))
    }

    pub(super) fn pages(&self, token: ClaimFrontierToken) -> Result<Vec<(usize, WorkReasons)>, SparseBatchError> {
        self.check(token.state_generation)?;
        self.frontier.validate(token, ClaimFrontierState::Pending).map_err(SparseBatchError::Frontier)?;
        let work = self.bindings.get(&token.epoch).ok_or(SparseBatchError::Corrupt)?;
        self.work.claims.get(&work.serial).cloned().ok_or(SparseBatchError::Corrupt)
    }

    pub(super) fn take_over(
        &mut self, token: ClaimFrontierToken, owner: u64,
    ) -> Result<(ClaimFrontierToken, Vec<(usize, WorkReasons)>), SparseBatchError> {
        let pages = self.pages(token)?;
        let token = self.frontier.take_over(token, owner).map_err(SparseBatchError::Frontier)?;
        Ok((token, pages))
    }

    pub(super) fn observe(
        &self, state_generation: u64, through: u64, requester: u64,
    ) -> Result<ClaimFrontierAction, SparseBatchError> {
        self.check(state_generation)?;
        if !self.work.available.is_empty() {
            return Err(SparseBatchError::Unsealed);
        }
        self.frontier.observe(state_generation, through, requester).map_err(SparseBatchError::Frontier)
    }

    pub(super) fn through(&self, state_generation: u64) -> Result<u64, SparseBatchError> {
        self.check(state_generation)?;
        if !self.work.available.is_empty() {
            return Err(SparseBatchError::Unsealed);
        }
        Ok(self.frontier.next_epoch)
    }

    pub(super) fn accept(&mut self, token: ClaimFrontierToken) -> Result<WorkClaimToken, SparseBatchError> {
        self.check(token.state_generation)?;
        let work = self.binding(token, ClaimFrontierState::Pending)?;
        self.frontier.accept(token).map_err(SparseBatchError::Frontier)?;
        Ok(work)
    }

    pub(super) fn receipt(&mut self, token: ClaimFrontierToken, fence: u64) -> Result<(), SparseBatchError> {
        self.check(token.state_generation)?;
        if fence == 0 {
            return Err(SparseBatchError::Frontier(ClaimFrontierError::Fence));
        }
        let work = self.binding(token, ClaimFrontierState::Accepted)?;
        if self.work.commit(work) != WorkClaimResolution::Committed {
            self.poisoned = true;
            return Err(SparseBatchError::Corrupt);
        }
        if let Err(error) = self.frontier.receipt(token, fence) {
            self.poisoned = true;
            return Err(SparseBatchError::Frontier(error));
        }
        self.bindings.remove(&token.epoch);
        Ok(())
    }

    pub(super) fn obsolete(&mut self, token: ClaimFrontierToken) -> Result<(), SparseBatchError> {
        self.check(token.state_generation)?;
        let work = self.binding(token, ClaimFrontierState::Pending)?;
        if self.work.commit(work) != WorkClaimResolution::Committed {
            self.poisoned = true;
            return Err(SparseBatchError::Corrupt);
        }
        if let Err(error) = self.frontier.consume_obsolete(token) {
            self.poisoned = true;
            return Err(SparseBatchError::Frontier(error));
        }
        self.bindings.remove(&token.epoch);
        Ok(())
    }

    pub(super) fn retry(&mut self, token: ClaimFrontierToken) -> Result<(), SparseBatchError> {
        self.check(token.state_generation)?;
        let work = self.binding(token, ClaimFrontierState::Pending)?;
        if self.work.restore(work) != WorkClaimResolution::Restored {
            self.poisoned = true;
            return Err(SparseBatchError::Corrupt);
        }
        if let Err(error) = self.frontier.consume_obsolete(token) {
            self.poisoned = true;
            return Err(SparseBatchError::Frontier(error));
        }
        self.bindings.remove(&token.epoch);
        Ok(())
    }

    fn poison_exact(
        &mut self, token: ClaimFrontierToken, work: WorkClaimToken,
    ) -> Result<(), SparseBatchError> {
        if token.state_generation != self.work.state_generation || work.state_generation != token.state_generation {
            return Err(SparseBatchError::StaleGeneration);
        }
        let resolution = self.work.commit(work);
        if !matches!(resolution, WorkClaimResolution::Committed | WorkClaimResolution::AlreadyFinished) {
            return Err(SparseBatchError::Corrupt);
        }
        if self.bindings.get(&token.epoch) == Some(&work) { self.bindings.remove(&token.epoch); }
        self.poisoned = true;
        Ok(())
    }

    pub(super) fn binding(
        &self, token: ClaimFrontierToken, state: ClaimFrontierState,
    ) -> Result<WorkClaimToken, SparseBatchError> {
        self.frontier.validate(token, state).map_err(SparseBatchError::Frontier)?;
        let work = *self.bindings.get(&token.epoch).ok_or(SparseBatchError::Corrupt)?;
        self.work.claims.contains_key(&work.serial).then_some(work).ok_or(SparseBatchError::Corrupt)
    }

    pub(super) fn replace_generation(
        &mut self, current: u64, replacement: u64, fence_allocation: Option<u64>,
    ) -> Result<(), SparseBatchError> {
        if current != self.work.state_generation {
            return Err(SparseBatchError::StaleGeneration);
        }
        // Generations are identities, not labels: reuse could resurrect an old epoch/lease tuple.
        if replacement <= current {
            return Err(SparseBatchError::StaleGeneration);
        }
        self.fence = match (self.fence, fence_allocation) {
            (None, None) => None,
            (Some(fence), Some(allocation)) if allocation > fence.allocation => {
                Some(SparseFenceIdentity { state_generation: replacement, allocation })
            }
            _ => return Err(SparseBatchError::Fence),
        };
        self.work.replace_generation(replacement);
        self.frontier = ClaimFrontier::new(replacement);
        self.bindings.clear();
        self.poisoned = false;
        Ok(())
    }
}

#[derive(Clone)]
#[allow(dead_code)]
pub(super) struct SparseBatches {
    pub(super) ledger: Arc<Mutex<SparseBatchLedger>>,
    pub(super) state_generation: u64,
}

#[allow(dead_code)]
impl SparseBatches {
    pub(super) fn new(state_generation: u64) -> Self {
        Self { ledger: Arc::new(Mutex::new(SparseBatchLedger::new(state_generation))), state_generation }
    }

    pub(super) fn with_fence(state_generation: u64, fence_allocation: u64) -> Option<Self> {
        if state_generation == 0 || fence_allocation == 0 { return None }
        let batches = Self::new(state_generation);
        batches.ledger.lock().unwrap().fence = Some(SparseFenceIdentity { state_generation, allocation: fence_allocation });
        Some(batches)
    }

    fn add_pages(&self, pages: impl IntoIterator<Item = usize>, reason: WorkReasons) -> bool {
        // Iterator code is caller code: finish it before taking the non-reentrant ledger mutex.
        let mut pages: Vec<_> = pages.into_iter().map(|page| page & !(PAGE - 1)).collect();
        pages.sort_unstable();
        pages.dedup();
        let mut ledger = self.ledger.lock().unwrap();
        if ledger.check(self.state_generation).is_err() { return false }
        ledger.work.add_pages(pages, reason);
        true
    }

    pub(super) fn add_dirty_pages(&self, pages: impl IntoIterator<Item = usize>) -> bool {
        self.add_pages(pages, WorkReasons::DIRTY)
    }

    pub(super) fn add_retry_pages(&self, pages: impl IntoIterator<Item = usize>) -> bool {
        self.add_pages(pages, WorkReasons::RETRY)
    }

    pub(super) fn add_zero_ranges(&self, ranges: &[(usize, usize)]) -> bool {
        let mut ledger = self.ledger.lock().unwrap();
        if ledger.check(self.state_generation).is_err() { return false }
        ledger.work.add_zero_ranges(ranges);
        true
    }

    /// Mirror one legacy upload attempt into an exact-generation batch. All three reason sets are
    /// added and claimed under one ledger lock so a future unlocked planner cannot observe only a
    /// prefix of the legacy journal.
    pub(super) fn seal_legacy(
        &self,
        owner: u64,
        zero: &[(usize, usize)],
        retry: &[usize],
        dirty: &[(usize, usize)],
    ) -> Result<Option<SparseBatchLease>, SparseBatchError> {
        let mut dirty_pages = Vec::new();
        for &(start, bytes) in dirty {
            let end = start.saturating_add(bytes);
            let mut page = start & !(PAGE - 1);
            while page < end {
                dirty_pages.push(page);
                let Some(next) = page.checked_add(PAGE) else { break };
                page = next;
            }
        }
        dirty_pages.sort_unstable();
        dirty_pages.dedup();

        let mut ledger = self.ledger.lock().unwrap();
        ledger.check(self.state_generation)?;
        ledger.work.add_zero_ranges(zero);
        ledger.work.add_retry_pages(retry.iter().copied());
        ledger.work.add_dirty_pages(dirty_pages);
        let result = ledger.seal(self.state_generation, owner, usize::MAX)?;
        Ok(result.map(|(token, pages)| SparseBatchLease { ledger: self.ledger.clone(), token, pages }))
    }

    pub(super) fn seal(&self, owner: u64, limit: usize) -> Result<Option<SparseBatchLease>, SparseBatchError> {
        let result = self.ledger.lock().unwrap().seal(self.state_generation, owner, limit)?;
        Ok(result.map(|(token, pages)| SparseBatchLease { ledger: self.ledger.clone(), token, pages }))
    }

    pub(super) fn observe(&self, through: u64, requester: u64) -> Result<ClaimFrontierAction, SparseBatchError> {
        self.ledger.lock().unwrap().observe(self.state_generation, through, requester)
    }

    pub(super) fn ready_receipt(&self, through: u64, requester: u64) -> Result<SparseReadyReceipt, ForegroundWaitError> {
        let ledger = self.ledger.lock().unwrap();
        let fence = ledger.fence.ok_or(ForegroundWaitError::Fence)?;
        match ledger.observe(self.state_generation, through, requester).map_err(ForegroundWaitError::Batch)? {
            ClaimFrontierAction::Ready { through, required_fence } => Ok(SparseReadyReceipt {
                state_generation: self.state_generation, fence, through, required_fence,
            }),
            _ => Err(ForegroundWaitError::NotReady),
        }
    }

    pub(super) fn through(&self) -> Result<u64, SparseBatchError> {
        self.ledger.lock().unwrap().through(self.state_generation)
    }

    pub(super) fn take_over(
        &self, token: ClaimFrontierToken, owner: u64,
    ) -> Result<SparseBatchLease, SparseBatchError> {
        let (token, pages) = self.ledger.lock().unwrap().take_over(token, owner)?;
        Ok(SparseBatchLease { ledger: self.ledger.clone(), token, pages })
    }

    pub(super) fn replace_generation(&self, replacement: u64) -> Result<Self, SparseBatchError> {
        self.ledger.lock().unwrap().replace_generation(self.state_generation, replacement, None)?;
        Ok(Self { ledger: self.ledger.clone(), state_generation: replacement })
    }

    pub(super) fn replace_generation_with_fence(
        &self, replacement: u64, fence_allocation: u64,
    ) -> Result<Self, SparseBatchError> {
        self.ledger.lock().unwrap().replace_generation(
            self.state_generation, replacement, Some(fence_allocation),
        )?;
        Ok(Self { ledger: self.ledger.clone(), state_generation: replacement })
    }
}

#[allow(dead_code)]
pub(super) struct SparseBatchLease {
    pub(super) ledger: Arc<Mutex<SparseBatchLedger>>,
    pub(super) token: ClaimFrontierToken,
    pub(super) pages: Vec<(usize, WorkReasons)>,
}

#[allow(dead_code)]
impl SparseBatchLease {
    pub(super) fn pages(&self) -> &[(usize, WorkReasons)] { &self.pages }

    pub(super) fn take_over(&self, owner: u64) -> Result<Self, SparseBatchError> {
        let (token, pages) = self.ledger.lock().unwrap().take_over(self.token, owner)?;
        Ok(Self { ledger: self.ledger.clone(), token, pages })
    }

    pub(super) fn accept(self) -> Result<AcceptedSparseBatch, SparseBatchError> {
        let work = self.ledger.lock().unwrap().accept(self.token)?;
        Ok(AcceptedSparseBatch { ledger: self.ledger.clone(), token: Some((self.token, work)) })
    }

    pub(super) fn obsolete(self) -> Result<(), SparseBatchError> {
        self.ledger.lock().unwrap().obsolete(self.token)
    }

    pub(super) fn retry(self) -> Result<(), SparseBatchError> {
        self.ledger.lock().unwrap().retry(self.token)
    }
}

/// Accepted work is fail-closed: losing its owner consumes the claim and poisons the generation.
#[allow(dead_code)]
pub(super) struct AcceptedSparseBatch {
    pub(super) ledger: Arc<Mutex<SparseBatchLedger>>,
    pub(super) token: Option<(ClaimFrontierToken, WorkClaimToken)>,
}

#[allow(dead_code)]
impl AcceptedSparseBatch {
    pub(super) fn receipt(mut self, fence: u64) -> Result<(), SparseBatchError> {
        let result = self.ledger.lock().unwrap().receipt(self.token.unwrap().0, fence);
        if result.is_ok() { self.token.take(); }
        result
    }
}

impl Drop for AcceptedSparseBatch {
    fn drop(&mut self) {
        if let Some((token, work)) = self.token.take() {
            let _ = self.ledger.lock().unwrap().poison_exact(token, work);
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[allow(dead_code)]
pub(super) struct SparseFenceIdentity {
    pub(super) state_generation: u64, pub(super) allocation: u64,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[allow(dead_code)]
pub(super) struct TitleQueueIdentity {
    pub(super) raw: usize, pub(super) generation: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) struct SparseReadyReceipt {
    pub(super) state_generation: u64, pub(super) fence: SparseFenceIdentity, pub(super) through: u64, pub(super) required_fence: Option<u64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) struct ForegroundWaitToken {
    pub(super) state_generation: u64, pub(super) fence: SparseFenceIdentity, pub(super) queue: TitleQueueIdentity, pub(super) serial: u64, pub(super) value: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ForegroundWaitState { Reserved, Accepted }

pub(super) struct ForegroundWaitRecord {
    pub(super) fence: SparseFenceIdentity, pub(super) installed: u64,
    pub(super) pending: Option<(ForegroundWaitToken, ForegroundWaitState)>, pub(super) uncertain: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) enum ForegroundWaitError {
    StaleGeneration, Fence, Queue, NotReady, Pending(ForegroundWaitToken),
    Uncertain, StaleToken, Exhausted,
    Batch(SparseBatchError),
}

#[allow(dead_code)]
pub(super) enum ForegroundWaitDecision {
    NoWait { through: u64 }, Installed { through: u64, value: u64 },
    Reserve(ForegroundWaitReservation),
}

#[allow(dead_code)]
pub(super) struct ForegroundWaitLedger {
    pub(super) state_generation: u64, pub(super) fence: SparseFenceIdentity,
    next_queue_generation: u64, next_serial: u64,
    pub(super) queues: BTreeMap<usize, u64>,
    pub(super) waits: BTreeMap<TitleQueueIdentity, ForegroundWaitRecord>,
}

#[allow(dead_code)]
impl ForegroundWaitLedger {
    pub(super) fn new(state_generation: u64, fence_allocation: u64) -> Option<Self> {
        if state_generation == 0 || fence_allocation == 0 { return None }
        Some(Self {
            state_generation,
            fence: SparseFenceIdentity { state_generation, allocation: fence_allocation },
            next_queue_generation: 0,
            next_serial: 0,
            queues: BTreeMap::new(),
            waits: BTreeMap::new(),
        })
    }

    pub(super) fn register_queue(&mut self, raw: usize) -> Result<TitleQueueIdentity, ForegroundWaitError> {
        if raw == 0 { return Err(ForegroundWaitError::Queue) }
        if let Some(&generation) = self.queues.get(&raw) {
            return Ok(TitleQueueIdentity { raw, generation });
        }
        let generation = self.next_queue_generation.checked_add(1).ok_or(ForegroundWaitError::Exhausted)?;
        self.next_queue_generation = generation;
        self.queues.insert(raw, generation);
        Ok(TitleQueueIdentity { raw, generation })
    }

    pub(super) fn retire_queue(&mut self, queue: TitleQueueIdentity) -> Result<(), ForegroundWaitError> {
        if self.queues.get(&queue.raw) != Some(&queue.generation) { return Err(ForegroundWaitError::Queue) }
        self.queues.remove(&queue.raw);
        self.waits.remove(&queue);
        Ok(())
    }

    pub(super) fn reserve(
        &mut self, queue: TitleQueueIdentity, ready: SparseReadyReceipt,
    ) -> Result<ForegroundWaitDecision, ForegroundWaitError> {
        if ready.state_generation != self.state_generation { return Err(ForegroundWaitError::StaleGeneration) }
        if ready.fence != self.fence { return Err(ForegroundWaitError::Fence) }
        if self.queues.get(&queue.raw) != Some(&queue.generation) { return Err(ForegroundWaitError::Queue) }
        if let Some(record) = self.waits.get(&queue) {
            if record.fence != ready.fence { return Err(ForegroundWaitError::Fence) }
            if record.uncertain { return Err(ForegroundWaitError::Uncertain) }
            if let Some((token, _)) = record.pending { return Err(ForegroundWaitError::Pending(token)) }
        }
        let Some(value) = ready.required_fence else { return Ok(ForegroundWaitDecision::NoWait { through: ready.through }) };
        if value == 0 { return Err(ForegroundWaitError::Fence) }
        let record = self.waits.entry(queue).or_insert(ForegroundWaitRecord {
            fence: ready.fence,
            installed: 0,
            pending: None,
            uncertain: false,
        });
        if record.installed >= value { return Ok(ForegroundWaitDecision::Installed { through: ready.through, value }) }
        let serial = self.next_serial.checked_add(1).ok_or(ForegroundWaitError::Exhausted)?;
        self.next_serial = serial;
        let token = ForegroundWaitToken { state_generation: self.state_generation, fence: ready.fence, queue, serial, value };
        record.pending = Some((token, ForegroundWaitState::Reserved));
        Ok(ForegroundWaitDecision::Reserve(ForegroundWaitReservation {
            ledger: None,
            token: Some(token),
            through: ready.through,
        }))
    }

    pub(super) fn transition(
        &mut self, token: ForegroundWaitToken, expected: ForegroundWaitState,
        replacement: Option<ForegroundWaitState>,
    ) -> Result<(), ForegroundWaitError> {
        if token.state_generation != self.state_generation { return Err(ForegroundWaitError::StaleGeneration) }
        if token.fence != self.fence { return Err(ForegroundWaitError::Fence) }
        if self.queues.get(&token.queue.raw) != Some(&token.queue.generation) {
            return Err(ForegroundWaitError::Queue);
        }
        let record = self.waits.get_mut(&token.queue).ok_or(ForegroundWaitError::StaleToken)?;
        if record.pending != Some((token, expected)) { return Err(ForegroundWaitError::StaleToken) }
        record.pending = replacement.map(|state| (token, state));
        Ok(())
    }

    pub(super) fn publish(&mut self, token: ForegroundWaitToken) -> Result<(), ForegroundWaitError> {
        self.transition(token, ForegroundWaitState::Accepted, None)?;
        self.waits.get_mut(&token.queue).unwrap().installed = token.value;
        Ok(())
    }

    fn uncertain(&mut self, token: ForegroundWaitToken) {
        if self.transition(token, ForegroundWaitState::Accepted, None).is_ok() {
            self.waits.get_mut(&token.queue).unwrap().uncertain = true;
        }
    }

    pub(super) fn replace_generation(
        &mut self, current: u64, replacement: u64, fence_allocation: u64,
    ) -> Result<(), ForegroundWaitError> {
        if current != self.state_generation || replacement <= current {
            return Err(ForegroundWaitError::StaleGeneration);
        }
        if fence_allocation <= self.fence.allocation { return Err(ForegroundWaitError::Fence) }
        self.state_generation = replacement;
        self.fence = SparseFenceIdentity { state_generation: replacement, allocation: fence_allocation };
        self.waits.clear();
        Ok(())
    }
}

#[derive(Clone)]
#[allow(dead_code)]
pub(super) struct ForegroundWaits(pub(super) Arc<Mutex<ForegroundWaitLedger>>);

#[allow(dead_code)]
impl ForegroundWaits {
    pub(super) fn new(state_generation: u64, fence_allocation: u64) -> Option<Self> {
        Some(Self(Arc::new(Mutex::new(ForegroundWaitLedger::new(state_generation, fence_allocation)?))))
    }

    pub(super) fn register_queue(&self, raw: usize) -> Result<TitleQueueIdentity, ForegroundWaitError> {
        self.0.lock().unwrap().register_queue(raw)
    }

    pub(super) fn fence(&self) -> SparseFenceIdentity { self.0.lock().unwrap().fence }

    pub(super) fn retire_queue(&self, queue: TitleQueueIdentity) -> Result<(), ForegroundWaitError> {
        self.0.lock().unwrap().retire_queue(queue)
    }

    pub(super) fn replace_generation(
        &self, current: u64, replacement: u64, fence_allocation: u64,
    ) -> Result<(), ForegroundWaitError> {
        self.0.lock().unwrap().replace_generation(current, replacement, fence_allocation)
    }

    pub(super) fn reserve(
        &self, queue: TitleQueueIdentity, ready: SparseReadyReceipt,
    ) -> Result<ForegroundWaitDecision, ForegroundWaitError> {
        let result = self.0.lock().unwrap().reserve(queue, ready)?;
        Ok(match result {
            ForegroundWaitDecision::Reserve(mut reservation) => {
                reservation.ledger = Some(self.0.clone());
                ForegroundWaitDecision::Reserve(reservation)
            }
            ready => ready,
        })
    }
}

#[allow(dead_code)]
pub(super) struct ForegroundWaitReservation {
    pub(super) ledger: Option<Arc<Mutex<ForegroundWaitLedger>>>, pub(super) token: Option<ForegroundWaitToken>, pub(super) through: u64,
}

#[allow(dead_code)]
impl ForegroundWaitReservation {
    pub(super) fn arm(mut self) -> Result<AcceptedForegroundWait, ForegroundWaitError> {
        let token = self.token.unwrap();
        self.ledger.as_ref().unwrap().lock().unwrap().transition(
            token, ForegroundWaitState::Reserved, Some(ForegroundWaitState::Accepted),
        )?;
        self.token.take();
        Ok(AcceptedForegroundWait { ledger: self.ledger.take().unwrap(), token: Some(token), through: self.through })
    }
}

impl Drop for ForegroundWaitReservation {
    fn drop(&mut self) {
        if let (Some(ledger), Some(token)) = (&self.ledger, self.token.take()) {
            let _ = ledger.lock().unwrap().transition(token, ForegroundWaitState::Reserved, None);
        }
    }
}

#[allow(dead_code)]
pub(super) struct AcceptedForegroundWait {
    pub(super) ledger: Arc<Mutex<ForegroundWaitLedger>>, pub(super) token: Option<ForegroundWaitToken>, pub(super) through: u64,
}

#[allow(dead_code)]
impl AcceptedForegroundWait {
    pub(super) fn publish(mut self) -> Result<(u64, u64), ForegroundWaitError> {
        let token = self.token.unwrap();
        self.ledger.lock().unwrap().publish(token)?;
        self.token.take();
        Ok((self.through, token.value))
    }

    pub(super) fn rollback(mut self) -> Result<(), ForegroundWaitError> {
        let token = self.token.unwrap();
        self.ledger.lock().unwrap().transition(token, ForegroundWaitState::Accepted, None)?;
        self.token.take();
        Ok(())
    }
}

impl Drop for AcceptedForegroundWait {
    fn drop(&mut self) {
        if let Some(token) = self.token.take() { self.ledger.lock().unwrap().uncertain(token) }
    }
}

/// Point-in-time identities needed to prove that planning and a later serialized upload commit
/// still refer to the same sparse page. `source` names the observed CPU page by chunk hash rather
/// than retaining a raw pointer across the unlocked interval. Title writes are outside sparse
/// state/upload exclusion, so a future commit must own or revalidate the bytes it actually copies.
#[derive(Clone, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) struct UploadPageObservation {
    pub(super) page: usize,
    pub(super) pool: (u32, u32),
    pub(super) hole: bool,
    pub(super) sent: Option<[u64; CHUNKS]>,
    pub(super) source: [u64; CHUNKS],
}

/// Owned point-in-time input for building a coordinated upload plan after releasing `STATE`.
/// Capture is the only step that needs the live mapping and title bytes; plan construction uses
/// these immutable observations, then commit revalidates them against the current State.
#[derive(Clone, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) struct UploadPlanningSnapshot {
    pub(super) state_generation: u64,
    pub(super) mapping_epoch: u64,
    pub(super) claimed: Vec<(usize, WorkReasons)>,
    observations: Vec<UploadPageObservation>,
}

#[allow(dead_code)]
impl UploadPlanningSnapshot {
    pub(super) fn capture(
        state_generation: u64,
        mapping_epoch: u64,
        claimed: &[(usize, WorkReasons)],
        mut observe: impl FnMut(usize) -> Option<UploadPageObservation>,
    ) -> Option<Self> {
        if state_generation == 0 { return None }
        let observations = claimed.iter().map(|&(page, _)| observe(page)).collect::<Option<Vec<_>>>()?;
        Some(Self { state_generation, mapping_epoch, claimed: claimed.to_vec(), observations })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) struct PlannedUploadPage {
    pub(super) page: usize,
    pub(super) tile: usize,
    pub(super) pool: (u32, u32),
    pub(super) reasons: WorkReasons,
    pub(super) zero: bool,
    pub(super) dirty: bool,
    pub(super) dirty_ranges: Vec<(usize, usize)>,
    pub(super) sent: Option<[u64; CHUNKS]>,
    pub(super) source: [u64; CHUNKS],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) enum UploadPlanInvalid {
    StateGeneration,
    MappingEpoch,
    MissingPage,
    Mapping,
    SentHashes,
    SourceHashes,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum LegacyParityRevalidation {
    Ready,
    RetryCurrentGeneration,
    RestartForGeneration,
}

/// Private owned stand-in for a future mapped staging allocation. Keeping the copied bytes here
/// makes it impossible for the record/execute callback to retain a borrowed title-memory view.
#[allow(dead_code)]
pub(super) struct OwnedUploadStaging {
    pub(super) range: UploadRingRange,
    pub(super) bytes: Box<[u8]>,
}

pub(super) fn build_upload_pages(
    claimed: &[(usize, WorkReasons)], mut observe: impl FnMut(usize) -> Option<UploadPageObservation>,
) -> Option<Vec<PlannedUploadPage>> {
    let mut pages = Vec::with_capacity(claimed.len());
    for &(page, reasons) in claimed {
        let observation = observe(page)?;
        if observation.page != page || observation.hole { return None }
        let dirty = reasons.0 & (WorkReasons::DIRTY.0 | WorkReasons::RETRY.0) != 0;
        let mut dirty_ranges = Vec::new();
        if dirty {
            let sent = observation.sent.as_ref().unwrap_or(&ZERO_HASHES);
            for (chunk, (&source, &previous)) in observation.source.iter().zip(sent).enumerate() {
                if source != previous { push_run(&mut dirty_ranges, page + chunk * CHUNK, CHUNK) }
            }
        }
        pages.push(PlannedUploadPage {
            page,
            tile: page & !(TILE - 1),
            pool: observation.pool,
            reasons,
            zero: reasons.0 & WorkReasons::ZERO.0 != 0,
            dirty,
            dirty_ranges,
            sent: observation.sent,
            source: observation.source,
        });
    }
    Some(pages)
}

fn validate_upload_pages(
    pages: &[PlannedUploadPage], mut observe: impl FnMut(usize) -> Option<UploadPageObservation>,
) -> Result<(), UploadPlanInvalid> {
    for planned in pages {
        let current = observe(planned.page).ok_or(UploadPlanInvalid::MissingPage)?;
        if current.page != planned.page
            || current.page & !(TILE - 1) != planned.tile
            || current.pool != planned.pool
            || current.hole
        {
            return Err(UploadPlanInvalid::Mapping);
        }
        if current.sent != planned.sent { return Err(UploadPlanInvalid::SentHashes) }
        if current.source != planned.source { return Err(UploadPlanInvalid::SourceHashes) }
    }
    Ok(())
}

#[derive(Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) enum CoordinatedSparseUploadError<C, E, S> {
    Invalid(UploadPlanInvalid),
    Reserve(UploadReservationError),
    Copy(C),
    StagingSize,
    Prepare(E),
    Accept(SparseBatchError),
    Signal(S),
    PublishReservation(UploadReservationError),
    PublishBatch(SparseBatchError),
}

/// New inert composition path: the plan owns a revocable batch lease rather than an independently
/// restoring work guard. Dropping before acceptance leaves the batch visible for foreground help.
#[allow(dead_code)]
pub(super) struct CoordinatedSparseUploadPlan {
    pub(super) lease: Option<SparseBatchLease>,
    pub(super) state_generation: u64,
    pub(super) mapping_epoch: u64,
    pub(super) pages: Vec<PlannedUploadPage>,
}

#[allow(dead_code)]
impl CoordinatedSparseUploadPlan {
    pub(super) fn build(
        lease: SparseBatchLease,
        state_generation: u64,
        mapping_epoch: u64,
        observe: impl FnMut(usize) -> Option<UploadPageObservation>,
    ) -> Option<Self> {
        let snapshot = UploadPlanningSnapshot::capture(
            state_generation, mapping_epoch, lease.pages(), observe,
        )?;
        Self::from_snapshot(lease, snapshot)
    }

    /// Build only from owned observations. A live caller captures `snapshot` under `STATE`, drops
    /// that lock, and performs this allocation/scanning work before reacquiring for `validate`.
    pub(super) fn from_snapshot(lease: SparseBatchLease, snapshot: UploadPlanningSnapshot) -> Option<Self> {
        if lease.token.state_generation != snapshot.state_generation
            || lease.pages() != snapshot.claimed
            || snapshot.observations.len() != snapshot.claimed.len()
        {
            return None;
        }
        let mut observations = snapshot.observations.into_iter();
        let pages = build_upload_pages(&snapshot.claimed, |page| {
            let observation = observations.next()?;
            (observation.page == page).then_some(observation)
        })?;
        Some(Self {
            lease: Some(lease),
            state_generation: snapshot.state_generation,
            mapping_epoch: snapshot.mapping_epoch,
            pages,
        })
    }

    pub(super) fn validate(
        &self,
        state_generation: u64,
        mapping_epoch: u64,
        observe: impl FnMut(usize) -> Option<UploadPageObservation>,
    ) -> Result<(), UploadPlanInvalid> {
        if state_generation != self.state_generation { return Err(UploadPlanInvalid::StateGeneration) }
        if mapping_epoch != self.mapping_epoch { return Err(UploadPlanInvalid::MappingEpoch) }
        validate_upload_pages(&self.pages, observe)
    }

    pub(super) fn obsolete(mut self) -> Result<(), SparseBatchError> {
        self.lease.take().expect("unfinished coordinated sparse upload plan").obsolete()
    }

    pub(super) fn retry(mut self) -> Result<(), SparseBatchError> {
        self.lease.take().expect("unfinished coordinated sparse upload plan").retry()
    }

    pub(super) fn commit_reserved<C, E, S>(
        mut self,
        state_generation: u64,
        mapping_epoch: u64,
        observe: impl FnMut(usize) -> Option<UploadPageObservation>,
        reservations: &UploadReservations,
        slot: usize,
        bytes: usize,
        copy: impl FnOnce(UploadRingRange, &[PlannedUploadPage]) -> Result<Vec<u8>, C>,
        prepare: impl FnOnce(&OwnedUploadStaging, &[PlannedUploadPage]) -> Result<(), E>,
        execute: impl FnOnce(&OwnedUploadStaging, &[PlannedUploadPage]),
        signal: impl FnOnce() -> Result<u64, S>,
    ) -> Result<UploadSubmissionReceipt, CoordinatedSparseUploadError<C, E, S>> {
        self.validate(state_generation, mapping_epoch, observe)
            .map_err(CoordinatedSparseUploadError::Invalid)?;
        let reservation = reservations.reserve_for(state_generation, slot, bytes)
            .map_err(CoordinatedSparseUploadError::Reserve)?;
        let range = reservation.range();
        let copied = copy(range, &self.pages).map_err(CoordinatedSparseUploadError::Copy)?;
        if copied.len() != bytes { return Err(CoordinatedSparseUploadError::StagingSize) }
        let staging = OwnedUploadStaging { range, bytes: copied.into_boxed_slice() };
        prepare(&staging, &self.pages).map_err(CoordinatedSparseUploadError::Prepare)?;

        let batch = self.lease.take().expect("finished coordinated sparse upload plan").accept()
            .map_err(CoordinatedSparseUploadError::Accept)?;
        let accepted = AcceptedCoordinatedUpload::new(reservation, batch);
        execute(&staging, &self.pages);
        let fence = signal().map_err(CoordinatedSparseUploadError::Signal)?;
        match accepted.publish(fence) {
            Ok(receipt) => Ok(receipt),
            Err(CoordinatedPublishError::Reservation(error)) => {
                Err(CoordinatedSparseUploadError::PublishReservation(error))
            }
            Err(CoordinatedPublishError::Batch(error)) => Err(CoordinatedSparseUploadError::PublishBatch(error)),
        }
    }
}

pub(super) enum LegacyParityUpload {
    Lease { lease: SparseBatchLease, state_generation: u64, mapping_epoch: u64 },
    Planned(CoordinatedSparseUploadPlan),
}

impl LegacyParityUpload {
    pub(super) fn revalidate(
        &self,
        state_generation: u64,
        mapping_epoch: u64,
        observe: impl FnMut(usize) -> Option<UploadPageObservation>,
    ) -> LegacyParityRevalidation {
        let plan = match self {
            Self::Lease { state_generation: planned_generation, mapping_epoch: planned_epoch, .. } => {
                return if state_generation != *planned_generation {
                    LegacyParityRevalidation::RestartForGeneration
                } else if mapping_epoch != *planned_epoch {
                    LegacyParityRevalidation::RetryCurrentGeneration
                } else {
                    LegacyParityRevalidation::Ready
                };
            }
            Self::Planned(plan) => plan,
        };
        match plan.validate(state_generation, mapping_epoch, observe) {
            Ok(()) => LegacyParityRevalidation::Ready,
            Err(UploadPlanInvalid::StateGeneration) => LegacyParityRevalidation::RestartForGeneration,
            Err(_) => LegacyParityRevalidation::RetryCurrentGeneration,
        }
    }

    pub(super) fn obsolete(self) -> Result<(), SparseBatchError> {
        match self {
            Self::Lease { lease, .. } => lease.obsolete(),
            Self::Planned(plan) => plan.obsolete(),
        }
    }

    pub(super) fn retry(self) -> Result<(), SparseBatchError> {
        match self {
            Self::Lease { lease, .. } => lease.retry(),
            Self::Planned(plan) => plan.retry(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) struct UploadReservationToken {
    pub(super) state_generation: u64,
    pub(super) serial: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) struct UploadRingRange {
    pub(super) start: u64,
    pub(super) end: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) struct UploadSubmissionReceipt {
    pub(super) token: UploadReservationToken,
    pub(super) fence: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) enum UploadReservationState {
    Reserved,
    Submitted { fence: u64, retired: bool },
    Cancelled,
    Poisoned,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(super) enum UploadReservationError {
    Poisoned,
    StaleGeneration,
    Slot,
    SlotBusy,
    Empty,
    TooLarge,
    Full,
    Exhausted,
    Missing,
    State,
    Fence,
}

pub(super) struct UploadReservationRecord {
    pub(super) slot: usize,
    pub(super) range: UploadRingRange,
    pub(super) state: UploadReservationState,
}

/// Inert ownership model for a later short upload commit phase. Ring positions only advance;
/// cancellation leaves a retired interval in the ordered ledger instead of rewinding across a
/// newer reservation. Submitted intervals become reusable only after their exact fence retires and
/// every older interval has retired. A failed ordering signal poisons the whole generation.
#[allow(dead_code)]
pub(super) struct UploadReservationLedger {
    pub(super) state_generation: u64,
    pub(super) capacity: u64,
    pub(super) alignment: u64,
    pub(super) next_serial: u64,
    pub(super) cursor: u64,
    pub(super) reclaimed: u64,
    pub(super) poisoned: bool,
    pub(super) slots: Vec<Option<u64>>,
    pub(super) order: VecDeque<u64>,
    pub(super) records: BTreeMap<u64, UploadReservationRecord>,
}

#[allow(dead_code)]
impl UploadReservationLedger {
    pub(super) fn new(state_generation: u64, slots: usize, capacity: usize, alignment: usize) -> Self {
        assert!(slots > 0);
        assert!(capacity > 0);
        assert!(alignment > 0 && alignment.is_power_of_two() && capacity % alignment == 0);
        Self {
            state_generation,
            capacity: capacity as u64,
            alignment: alignment as u64,
            next_serial: 0,
            cursor: 0,
            reclaimed: 0,
            poisoned: false,
            slots: vec![None; slots],
            order: VecDeque::new(),
            records: BTreeMap::new(),
        }
    }

    pub(super) fn reserve(
        &mut self, state_generation: u64, slot: usize, bytes: usize,
    ) -> Result<(UploadReservationToken, UploadRingRange), UploadReservationError> {
        if state_generation != self.state_generation {
            return Err(UploadReservationError::StaleGeneration);
        }
        if self.poisoned {
            return Err(UploadReservationError::Poisoned);
        }
        let owner = self.slots.get(slot).ok_or(UploadReservationError::Slot)?;
        if owner.is_some() {
            return Err(UploadReservationError::SlotBusy);
        }
        if bytes == 0 {
            return Err(UploadReservationError::Empty);
        }
        if bytes as u64 > self.capacity {
            return Err(UploadReservationError::TooLarge);
        }
        let (cursor, reclaimed) = if self.order.is_empty() {
            let offset = self.cursor % self.capacity;
            let boundary = if offset == 0 {
                self.cursor
            } else {
                self.cursor.checked_add(self.capacity - offset).ok_or(UploadReservationError::Exhausted)?
            };
            (boundary, boundary)
        } else {
            (self.cursor, self.reclaimed)
        };
        let mask = self.alignment - 1;
        let mut start = cursor.checked_add(mask).ok_or(UploadReservationError::Exhausted)? & !mask;
        let offset = start % self.capacity;
        if offset.checked_add(bytes as u64).ok_or(UploadReservationError::Exhausted)? > self.capacity {
            start = start.checked_add(self.capacity - offset).ok_or(UploadReservationError::Exhausted)?;
        }
        let end = start.checked_add(bytes as u64).ok_or(UploadReservationError::Exhausted)?;
        if end.checked_sub(reclaimed).ok_or(UploadReservationError::Exhausted)? > self.capacity {
            return Err(UploadReservationError::Full);
        }
        let serial = self.next_serial.checked_add(1).ok_or(UploadReservationError::Exhausted)?;
        self.next_serial = serial;
        self.cursor = end;
        self.reclaimed = reclaimed;
        self.slots[slot] = Some(serial);
        let range = UploadRingRange { start, end };
        self.order.push_back(serial);
        self.records.insert(serial, UploadReservationRecord { slot, range, state: UploadReservationState::Reserved });
        Ok((UploadReservationToken { state_generation, serial }, range))
    }

    pub(super) fn submit(&mut self, token: UploadReservationToken, fence: u64) -> Result<(), UploadReservationError> {
        let record = self.record_mut(token)?;
        if record.state != UploadReservationState::Reserved || fence == 0 {
            return Err(UploadReservationError::State);
        }
        record.state = UploadReservationState::Submitted { fence, retired: false };
        Ok(())
    }

    pub(super) fn complete(&mut self, receipt: UploadSubmissionReceipt) -> Result<u64, UploadReservationError> {
        let record = self.record_mut(receipt.token)?;
        match record.state {
            UploadReservationState::Submitted { fence: expected, retired: false } if expected == receipt.fence => {
                record.state = UploadReservationState::Submitted { fence: receipt.fence, retired: true };
                let slot = record.slot;
                self.slots[slot] = None;
                Ok(self.reclaim())
            }
            UploadReservationState::Submitted { fence: expected, .. } if expected != receipt.fence => {
                Err(UploadReservationError::Fence)
            }
            _ => Err(UploadReservationError::State),
        }
    }

    pub(super) fn cancel(&mut self, token: UploadReservationToken) -> Result<u64, UploadReservationError> {
        let record = self.record_mut(token)?;
        if record.state != UploadReservationState::Reserved {
            return Err(UploadReservationError::State);
        }
        record.state = UploadReservationState::Cancelled;
        let slot = record.slot;
        self.slots[slot] = None;
        Ok(self.reclaim())
    }

    pub(super) fn poison(&mut self, token: UploadReservationToken) -> Result<(), UploadReservationError> {
        let record = self.record_mut(token)?;
        if record.state != UploadReservationState::Reserved {
            return Err(UploadReservationError::State);
        }
        record.state = UploadReservationState::Poisoned;
        self.poisoned = true;
        Ok(())
    }

    /// Fail closed even after submission publication: no slot or ring byte in this generation may
    /// be reused when the matching batch receipt could not be published.
    fn poison_generation(&mut self, token: UploadReservationToken) {
        if token.state_generation != self.state_generation { return }
        if let Some(record) = self.records.get_mut(&token.serial) {
            if matches!(record.state, UploadReservationState::Reserved | UploadReservationState::Submitted { .. }) {
                record.state = UploadReservationState::Poisoned;
            }
        }
        self.poisoned = true;
    }

    fn record_mut(
        &mut self, token: UploadReservationToken,
    ) -> Result<&mut UploadReservationRecord, UploadReservationError> {
        if token.state_generation != self.state_generation {
            return Err(UploadReservationError::StaleGeneration);
        }
        self.records.get_mut(&token.serial).ok_or(UploadReservationError::Missing)
    }

    pub(super) fn reclaim(&mut self) -> u64 {
        while let Some(&serial) = self.order.front() {
            let retired = self.records.get(&serial).is_some_and(|record| match record.state {
                UploadReservationState::Cancelled => true,
                UploadReservationState::Submitted { retired, .. } => retired,
                UploadReservationState::Reserved | UploadReservationState::Poisoned => false,
            });
            if !retired {
                break;
            }
            let record = self.records.remove(&serial).unwrap();
            self.reclaimed = record.range.end;
            self.order.pop_front();
        }
        self.reclaimed
    }
}

#[derive(Clone)]
#[allow(dead_code)]
pub(super) struct UploadReservations(pub(super) Arc<Mutex<UploadReservationLedger>>);

#[allow(dead_code)]
impl UploadReservations {
    pub(super) fn new(state_generation: u64, slots: usize, capacity: usize, alignment: usize) -> Self {
        Self(Arc::new(Mutex::new(UploadReservationLedger::new(state_generation, slots, capacity, alignment))))
    }

    pub(super) fn reserve(&self, slot: usize, bytes: usize) -> Result<UploadReservation, UploadReservationError> {
        let mut ledger = self.0.lock().unwrap();
        let generation = ledger.state_generation;
        let (token, range) = ledger.reserve(generation, slot, bytes)?;
        Ok(UploadReservation { ledger: self.0.clone(), token: Some(token), range })
    }

    fn reserve_for(
        &self, state_generation: u64, slot: usize, bytes: usize,
    ) -> Result<UploadReservation, UploadReservationError> {
        let (token, range) = self.0.lock().unwrap().reserve(state_generation, slot, bytes)?;
        Ok(UploadReservation { ledger: self.0.clone(), token: Some(token), range })
    }

    pub(super) fn complete(&self, receipt: UploadSubmissionReceipt) -> Result<u64, UploadReservationError> {
        self.0.lock().unwrap().complete(receipt)
    }
}

#[allow(dead_code)]
pub(super) struct UploadReservation {
    pub(super) ledger: Arc<Mutex<UploadReservationLedger>>,
    pub(super) token: Option<UploadReservationToken>,
    pub(super) range: UploadRingRange,
}

#[allow(dead_code)]
impl UploadReservation {
    pub(super) fn range(&self) -> UploadRingRange { self.range }

    pub(super) fn submit(mut self, fence: u64) -> Result<UploadSubmissionReceipt, UploadReservationError> {
        let token = self.token.unwrap();
        self.ledger.lock().unwrap().submit(token, fence)?;
        self.token.take();
        Ok(UploadSubmissionReceipt { token, fence })
    }

    pub(super) fn poison(mut self) -> Result<(), UploadReservationError> {
        let token = self.token.unwrap();
        self.ledger.lock().unwrap().poison(token)?;
        self.token.take();
        Ok(())
    }

    /// Publish after execute acceptance. Publication failure is fail-closed: the exact record and
    /// its entire generation are poisoned instead of being cancelled by this guard's destructor.
    pub(super) fn publish_after_accept(mut self, fence: u64) -> Result<UploadSubmissionReceipt, UploadReservationError> {
        let token = self.token.take().expect("finished upload reservation");
        let mut ledger = self.ledger.lock().unwrap();
        if fence == 0 {
            let _ = ledger.poison(token);
            return Err(UploadReservationError::State);
        }
        match ledger.submit(token, fence) {
            Ok(()) => Ok(UploadSubmissionReceipt { token, fence }),
            Err(error) => {
                let _ = ledger.poison(token);
                Err(error)
            }
        }
    }
}

impl Drop for UploadReservation {
    fn drop(&mut self) {
        if let Some(token) = self.token.take() {
            let _ = self.ledger.lock().unwrap().cancel(token);
        }
    }
}

pub(super) enum CoordinatedPublishError {
    Reservation(UploadReservationError),
    Batch(SparseBatchError),
}

/// Own both accepted ledgers. Any exit before both receipts are published poisons both generation
/// domains, including the narrow boundary after reservation submission but before frontier receipt.
pub(super) struct AcceptedCoordinatedUpload {
    pub(super) reservation: Option<UploadReservation>,
    reservation_token: UploadReservationToken,
    reservation_ledger: Arc<Mutex<UploadReservationLedger>>,
    pub(super) batch: Option<AcceptedSparseBatch>,
    pub(super) batch_token: ClaimFrontierToken,
    pub(super) batch_ledger: Arc<Mutex<SparseBatchLedger>>,
    armed: bool,
}

impl AcceptedCoordinatedUpload {
    pub(super) fn new(reservation: UploadReservation, batch: AcceptedSparseBatch) -> Self {
        Self {
            reservation_token: reservation.token.unwrap(),
            reservation_ledger: reservation.ledger.clone(),
            batch_token: batch.token.unwrap().0,
            batch_ledger: batch.ledger.clone(),
            reservation: Some(reservation),
            batch: Some(batch),
            armed: true,
        }
    }

    pub(super) fn publish(mut self, fence: u64) -> Result<UploadSubmissionReceipt, CoordinatedPublishError> {
        let receipt = self.reservation.take().unwrap().publish_after_accept(fence)
            .map_err(CoordinatedPublishError::Reservation)?;
        self.batch.take().unwrap().receipt(fence).map_err(CoordinatedPublishError::Batch)?;
        self.armed = false;
        Ok(receipt)
    }
}

impl Drop for AcceptedCoordinatedUpload {
    fn drop(&mut self) {
        if !self.armed { return }
        if let Some(reservation) = self.reservation.take() { let _ = reservation.poison(); }
        if let Some(batch) = self.batch.take() { drop(batch); }
        self.reservation_ledger.lock().unwrap().poison_generation(self.reservation_token);
        let mut batches = self.batch_ledger.lock().unwrap();
        if batches.work.state_generation == self.batch_token.state_generation { batches.poisoned = true }
    }
}

/// Coordination ownership attached to one live sparse state generation. Keeping the three
/// ledgers together prevents a later activation from pairing work, waits, or ring reservations
/// from different device/fence generations.
#[allow(dead_code)]
#[derive(Clone)]
pub(super) struct SparseCoordination {
    pub(super) batches: SparseBatches,
    pub(super) waits: ForegroundWaits,
    pub(super) reservations: UploadReservations,
}

impl SparseCoordination {
    pub(super) fn new(state_generation: u64, fence_allocation: u64) -> Option<Self> {
        Some(Self {
            batches: SparseBatches::with_fence(state_generation, fence_allocation)?,
            waits: ForegroundWaits::new(state_generation, fence_allocation)?,
            reservations: UploadReservations::new(state_generation, UPLOAD_SLOTS, staging_bytes(), RING_ALIGN),
        })
    }

    pub(super) fn seal_legacy(
        &self,
        owner: u64,
        zero: &[(usize, usize)],
        retry: &[usize],
        dirty: &[(usize, usize)],
    ) -> Result<Option<SparseBatchLease>, SparseBatchError> {
        self.batches.seal_legacy(owner, zero, retry, dirty)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::hle::d3d12x) enum PreparationOutcome {
    Ready,
    RetryRequired,
    ExecutedUntracked,
    /// a tile that the GPU writes a value into has no memory: nothing was done, and the submit may
    /// begin again once it has (`wait_for_due`), with no lock or guard held in between
    NoMemory,
}

impl From<SubmitResult> for PreparationOutcome {
    fn from(result: SubmitResult) -> Self {
        match result {
            SubmitResult::Submitted => Self::Ready,
            SubmitResult::NotSubmitted => Self::RetryRequired,
            SubmitResult::Unordered => Self::ExecutedUntracked,
        }
    }
}

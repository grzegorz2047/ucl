use super::*;

#[test]
fn exact_retirement_forgets_cache_but_inflight_batch_keeps_its_fence() {
    use std::sync::Arc;
    let old = Arc::new(7u32);
    let mut fences = FxHashMap::default();
    fences.insert(0xA, (old.clone(), 3));
    let batch_mark = fences[&0xA].0.clone();

    assert!(fences.contains_key(&0xA), "marker failure must leave the cache pinned");
    let gone = remove_queue_fence(&mut fences, 0xA).expect("exact retirement callback");
    assert!(fences.is_empty() && Arc::ptr_eq(&gone.0, &batch_mark));
    drop(gone);
    drop(old);
    assert_eq!(Arc::strong_count(&batch_mark), 1, "cache removal invalidated an in-flight batch mark");

    let replacement = Arc::new(9u32);
    fences.insert(0xA, (replacement.clone(), 1));
    assert!(!Arc::ptr_eq(&batch_mark, &fences[&0xA].0), "reused raw address kept the retired generation's fence");
}

#[test]
fn retirement_fence_poll_is_unlocked_and_new_requirements_fail_closed() {
    use std::sync::{atomic::{AtomicU64, AtomicUsize, Ordering}, Arc};
    let first = Arc::new(AtomicU64::new(1));
    let late = Arc::new(AtomicU64::new(9));
    let state = Mutex::new(vec![first.clone(), first.clone()]);
    let polls = AtomicUsize::new(0);

    let snapshot = state.lock().unwrap().clone();
    let observed = poll_unique(snapshot, |fence| Arc::as_ptr(fence) as usize, |fence| {
        assert!(state.try_lock().is_ok(), "completion polling held sparse state");
        state.lock().unwrap().push(late.clone());
        polls.fetch_add(1, Ordering::Relaxed);
        fence.load(Ordering::Relaxed)
    });

    assert_eq!(polls.load(Ordering::Relaxed), 1, "the same fence is queried once");
    assert_eq!(observed_completion(&observed, &first, Arc::ptr_eq), 1);
    assert!(observed_completion(&observed, &first, Arc::ptr_eq) < 2, "a higher mark added during polling remains held");
    assert_eq!(observed_completion(&observed, &late, Arc::ptr_eq), 0, "a newly added fence remains held");
}

#[test]
fn title_queue_wait_reservation_is_monotonic_and_per_queue() {
    let mut waited = FxHashMap::default();
    assert!(!reserve_queue_wait(&mut waited, 1, 0));
    assert!(reserve_queue_wait(&mut waited, 1, 4));
    assert!(!reserve_queue_wait(&mut waited, 1, 4));
    assert!(!reserve_queue_wait(&mut waited, 1, 3));
    assert!(reserve_queue_wait(&mut waited, 2, 3));
    assert!(reserve_queue_wait(&mut waited, 1, 5));
    assert_eq!(waited, FxHashMap::from_iter([(1, 5), (2, 3)]));
}

#[test]
fn failed_write_watch_pages_survive_until_a_ready_retry() {
    let runs = [(0x1040, PAGE), (0x2000, CHUNK)];
    assert_eq!(retry_journal(PreparationOutcome::RetryRequired, vec![], &runs), [0x1000, 0x2000]);
    assert!(retry_journal(PreparationOutcome::Ready, vec![], &runs).is_empty());
    assert_eq!(retry_journal(PreparationOutcome::ExecutedUntracked, vec![0x3000], &runs), [0x1000, 0x2000, 0x3000]);
}

#[test]
fn late_claim_completion_cannot_change_a_newer_owner() {
    let mut ledger = WorkClaimLedger::new(11);
    ledger.add_dirty_pages([0x8000]);
    let old = ledger.claim(1).unwrap();
    assert_eq!(ledger.commit(old.token), WorkClaimResolution::Committed);

    ledger.add_retry_pages([0x8000]);
    let newer = ledger.claim(1).unwrap();
    assert_eq!(ledger.restore(old.token), WorkClaimResolution::AlreadyFinished);
    assert_eq!(ledger.owners.get(&0x8000), Some(&newer.token.serial));
    assert_eq!(ledger.commit(newer.token), WorkClaimResolution::Committed);
    assert!(ledger.available.is_empty());
}

#[test]
fn foreground_queue_cannot_pass_or_steal_an_unreceipted_claim() {
    let mut frontier = ClaimFrontier::new(23);
    let planner = frontier.claim(100).unwrap();
    assert_eq!(
        frontier.observe(23, planner.epoch, 200),
        Ok(ClaimFrontierAction::TakeOver(planner)),
        "another queue mistook pending planner work for an empty frontier",
    );

    let helper = frontier.take_over(planner, 200).unwrap();
    assert_eq!(frontier.accept(planner), Err(ClaimFrontierError::StaleToken));
    assert_eq!(frontier.receipt(planner, 7), Err(ClaimFrontierError::StaleToken));
    assert_eq!(frontier.consume_obsolete(planner), Err(ClaimFrontierError::StaleToken));
    assert_eq!(frontier.take_over(planner, 300), Err(ClaimFrontierError::StaleToken));
    assert_eq!(frontier.observe(23, helper.epoch, 200), Ok(ClaimFrontierAction::Progress(helper)));

    frontier.accept(helper).unwrap();
    assert_eq!(frontier.take_over(helper, 100), Err(ClaimFrontierError::WrongState));
    assert_eq!(frontier.consume_obsolete(helper), Err(ClaimFrontierError::WrongState));
    assert_eq!(
        frontier.observe(23, helper.epoch, 100),
        Ok(ClaimFrontierAction::WaitForReceipt(helper)),
        "accepted GPU work was exposed for retry",
    );
    frontier.receipt(helper, 7).unwrap();
    assert_eq!(
        frontier.observe(23, helper.epoch, 100),
        Ok(ClaimFrontierAction::Ready { through: helper.epoch, required_fence: Some(7) }),
    );
}

#[test]
fn receipts_and_obsolete_holes_advance_only_a_contiguous_frontier() {
    let mut frontier = ClaimFrontier::new(29);
    let first = frontier.claim(1).unwrap();
    let second = frontier.claim(2).unwrap();
    let hole = frontier.claim(3).unwrap();
    frontier.accept(first).unwrap();
    frontier.accept(second).unwrap();
    frontier.receipt(second, 11).unwrap();
    frontier.consume_obsolete(hole).unwrap();

    assert_eq!(frontier.retired_through, 0, "out-of-order terminal work crossed the first claim");
    assert_eq!(
        frontier.observe(29, hole.epoch, 9),
        Ok(ClaimFrontierAction::WaitForReceipt(first)),
    );
    frontier.receipt(first, 8).unwrap();
    assert_eq!(frontier.retired_through, hole.epoch, "an obsolete hole left the frontier stuck");
    assert_eq!(
        frontier.observe(29, hole.epoch, 9),
        Ok(ClaimFrontierAction::Ready { through: hole.epoch, required_fence: Some(11) }),
    );
    assert_eq!(
        frontier.observe(29, first.epoch, 9),
        Ok(ClaimFrontierAction::Ready { through: first.epoch, required_fence: Some(8) }),
        "an older observer unnecessarily inherited a newer fence",
    );
}

#[test]
fn frontier_rejects_wrong_generations_unknown_epochs_and_invalid_receipts() {
    let mut frontier = ClaimFrontier::new(31);
    let token = frontier.claim(4).unwrap();
    assert_eq!(frontier.observe(30, token.epoch, 4), Err(ClaimFrontierError::StaleGeneration));
    assert_eq!(frontier.observe(31, token.epoch + 1, 4), Err(ClaimFrontierError::UnknownEpoch));
    assert_eq!(frontier.receipt(token, 1), Err(ClaimFrontierError::WrongState));
    frontier.accept(token).unwrap();
    assert_eq!(frontier.receipt(token, 0), Err(ClaimFrontierError::Fence));
    assert_eq!(frontier.observe(31, 0, 4), Ok(ClaimFrontierAction::Ready { through: 0, required_fence: None }));

    let stale_generation = ClaimFrontierToken { state_generation: 32, ..token };
    assert_eq!(frontier.receipt(stale_generation, 1), Err(ClaimFrontierError::StaleGeneration));
}

#[test]
fn frontier_epoch_and_lease_overflow_fail_without_partial_publication() {
    let mut epoch = ClaimFrontier::new(37);
    epoch.next_epoch = u64::MAX;
    assert_eq!(epoch.claim(1), Err(ClaimFrontierError::Exhausted));
    assert!(epoch.records.is_empty());

    let mut lease = ClaimFrontier::new(41);
    lease.next_lease = u64::MAX;
    assert_eq!(lease.claim(1), Err(ClaimFrontierError::Exhausted));
    assert_eq!(lease.next_epoch, 0);
    assert!(lease.records.is_empty());

    let mut takeover = ClaimFrontier::new(43);
    let token = takeover.claim(1).unwrap();
    takeover.next_lease = u64::MAX;
    assert_eq!(takeover.take_over(token, 2), Err(ClaimFrontierError::Exhausted));
    assert_eq!(takeover.observe(43, token.epoch, 1), Ok(ClaimFrontierAction::Progress(token)));
}

#[test]
fn work_claim_ledger_merges_orders_and_restores_exact_out_of_order_work() {
    let mut ledger = WorkClaimLedger::new(7);
    ledger.add_zero_ranges(&[(0x3000, 2 * PAGE)]);
    ledger.add_retry_pages([0x3001, 0x1000, 0x1000]);
    ledger.add_dirty_pages([0x4000, 0x6001, 0x6000]);

    let first = ledger.claim(2).unwrap();
    assert_eq!(first.pages.iter().map(|(page, reasons)| (*page, reasons.0)).collect::<Vec<_>>(), [
        (0x1000, WorkReasons::RETRY.0),
        (0x3000, WorkReasons::ZERO.0 | WorkReasons::RETRY.0),
    ]);
    let second = ledger.claim(8).unwrap();
    assert_eq!(second.pages.iter().map(|(page, reasons)| (*page, reasons.0)).collect::<Vec<_>>(), [
        (0x4000, WorkReasons::ZERO.0 | WorkReasons::DIRTY.0),
        (0x6000, WorkReasons::DIRTY.0),
    ]);

    ledger.add_dirty_pages([0x1000]);
    assert!(ledger.claim(1).is_none(), "new work escaped an older owner of the same page");
    assert_eq!(ledger.cancel(second.token), WorkClaimResolution::Restored);
    let out_of_order = ledger.claim(1).unwrap();
    assert_eq!(out_of_order.pages[0].0, 0x4000);
    assert_eq!(ledger.commit(first.token), WorkClaimResolution::Committed);
    let later = ledger.claim(1).unwrap();
    assert_eq!(later.pages, [(0x1000, WorkReasons::DIRTY)]);
    assert_eq!(ledger.commit(later.token), WorkClaimResolution::Committed);
    assert_eq!(ledger.cancel(out_of_order.token), WorkClaimResolution::Restored);
    let restored = ledger.claim(8).unwrap();
    assert_eq!(restored.pages.iter().map(|(page, _)| *page).collect::<Vec<_>>(), [0x4000, 0x6000]);
}

#[test]
fn replaced_sparse_batch_handles_reject_stale_additions() {
    let batches = SparseBatches::new(17);
    let stale_clone = batches.clone();
    let current = batches.replace_generation(18).unwrap();
    assert!(!batches.add_dirty_pages([0xC000]));
    assert!(!stale_clone.add_retry_pages([0xD000]));
    assert!(matches!(batches.seal(1, 1), Err(SparseBatchError::StaleGeneration)));
    assert!(matches!(stale_clone.replace_generation(19), Err(SparseBatchError::StaleGeneration)));
    assert!(current.add_dirty_pages([0xB000]));
    assert_eq!(current.seal(1, 1).unwrap().unwrap().pages()[0].0, 0xB000);
}

#[test]
fn sparse_batch_takeover_revokes_without_restoring_or_duplicating_work() {
    let batches = SparseBatches::new(47);
    assert!(batches.add_dirty_pages([0x1_1000]));
    let old = batches.seal(1, 1).unwrap().unwrap();
    let through = batches.through().unwrap();
    assert_eq!(old.pages()[0].0, 0x1_1000);

    let replacement = old.take_over(2).unwrap();
    assert!(matches!(
        old.obsolete(),
        Err(SparseBatchError::Frontier(ClaimFrontierError::StaleToken)),
    ));
    assert_eq!(replacement.pages()[0].0, 0x1_1000);
    replacement.accept().unwrap().receipt(5).unwrap();
    assert_eq!(
        batches.observe(through, 9),
        Ok(ClaimFrontierAction::Ready { through, required_fence: Some(5) }),
        "the revoked owner restored or duplicated its work",
    );
    assert!(batches.seal(3, 1).unwrap().is_none());
}

#[test]
fn dropped_pending_batch_remains_visible_for_foreground_takeover() {
    let batches = SparseBatches::new(53);
    assert!(batches.add_dirty_pages([0x2_1000]));
    let abandoned = batches.seal(10, 1).unwrap().unwrap();
    let token = abandoned.token;
    let through = batches.through().unwrap();
    drop(abandoned);
    assert_eq!(batches.observe(through, 20), Ok(ClaimFrontierAction::TakeOver(token)));

    let foreground = batches.take_over(token, 20).unwrap();
    foreground.accept().unwrap().receipt(7).unwrap();
    assert_eq!(
        batches.observe(through, 20),
        Ok(ClaimFrontierAction::Ready { through, required_fence: Some(7) }),
    );
}

#[test]
fn sparse_batch_producers_are_collected_before_locking() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let batches = SparseBatches::new(57);
    let unlocked = AtomicBool::new(false);
    let ledger = batches.ledger.clone();
    let pages = std::iter::once_with(|| { unlocked.store(ledger.try_lock().is_ok(), Ordering::Relaxed); 0x2_2001 });
    assert!(batches.add_dirty_pages(pages));
    assert!(unlocked.load(Ordering::Relaxed), "a producer iterator ran under the batch lock");
    assert_eq!(batches.seal(1, 1).unwrap().unwrap().pages()[0].0, 0x2_2000);
}

#[test]
fn sparse_batch_ready_requires_new_reasons_to_be_sealed() {
    let batches = SparseBatches::new(59);
    assert!(batches.add_dirty_pages([0x3_1000]));
    let first = batches.seal(1, 1).unwrap().unwrap();
    let first_epoch = batches.through().unwrap();
    assert!(batches.add_dirty_pages([0x3_1001]));
    assert_eq!(batches.through(), Err(SparseBatchError::Unsealed));
    assert_eq!(batches.observe(first_epoch, 2), Err(SparseBatchError::Unsealed));

    first.accept().unwrap().receipt(8).unwrap();
    assert_eq!(batches.through(), Err(SparseBatchError::Unsealed));
    let successor = batches.seal(2, 1).unwrap().unwrap();
    let through = batches.through().unwrap();
    assert!(through > first_epoch);
    successor.obsolete().unwrap();
    assert_eq!(
        batches.observe(through, 2),
        Ok(ClaimFrontierAction::Ready { through, required_fence: Some(8) }),
    );
}

#[test]
fn sparse_batch_receipts_are_contiguous_and_acceptance_is_fail_closed() {
    let batches = SparseBatches::new(61);
    assert!(batches.add_dirty_pages([0x4_1000, 0x4_2000]));
    let first = batches.seal(1, 1).unwrap().unwrap();
    let second = batches.seal(2, 1).unwrap().unwrap();
    let through = batches.through().unwrap();
    let first_token = first.token;
    let first = first.accept().unwrap();
    let second = second.accept().unwrap();
    second.receipt(11).unwrap();
    assert_eq!(batches.observe(through, 3), Ok(ClaimFrontierAction::WaitForReceipt(first_token)));
    first.receipt(8).unwrap();
    assert_eq!(
        batches.observe(through, 3),
        Ok(ClaimFrontierAction::Ready { through, required_fence: Some(11) }),
    );

    assert!(batches.add_dirty_pages([0x4_3000]));
    let accepted = batches.seal(4, 1).unwrap().unwrap().accept().unwrap();
    let accepted_token = accepted.token.unwrap().0;
    assert!(matches!(
        batches.take_over(accepted_token, 5),
        Err(SparseBatchError::Frontier(ClaimFrontierError::WrongState)),
    ));
    drop(accepted);
    assert_eq!(batches.through(), Err(SparseBatchError::Poisoned));

    let current = batches.replace_generation(62).unwrap();
    assert_eq!(batches.through(), Err(SparseBatchError::StaleGeneration));
    assert!(matches!(current.replace_generation(61), Err(SparseBatchError::StaleGeneration)));
    assert!(matches!(current.take_over(accepted_token, 6), Err(SparseBatchError::StaleGeneration)));
    assert!(current.add_dirty_pages([0x5_1000]));
    let stale = current.seal(6, 1).unwrap().unwrap();
    let replacement = current.replace_generation(63).unwrap();
    assert_eq!(stale.obsolete(), Err(SparseBatchError::StaleGeneration));
    assert_eq!(replacement.through(), Ok(0));
    assert!(matches!(SparseBatches::new(u64::MAX).replace_generation(0), Err(SparseBatchError::StaleGeneration)));
}

#[test]
fn live_sparse_coordination_owns_one_exact_generation() {
    let coordination = SparseCoordination::new(101, 501).unwrap();
    {
        let batches = coordination.batches.ledger.lock().unwrap();
        assert_eq!(batches.work.state_generation, 101);
        assert_eq!(batches.fence, Some(SparseFenceIdentity { state_generation: 101, allocation: 501 }));
    }
    assert_eq!(coordination.waits.fence(), SparseFenceIdentity { state_generation: 101, allocation: 501 });
    let reservation = coordination.reservations.reserve(0, RING_ALIGN).unwrap();
    assert_eq!(reservation.token.unwrap().state_generation, 101);
    assert!(SparseCoordination::new(0, 501).is_none());
    assert!(SparseCoordination::new(101, 0).is_none());
}

#[test]
fn legacy_sparse_attempt_is_mirrored_and_retired_as_one_exact_batch() {
    let coordination = SparseCoordination::new(103, 503).unwrap();
    let snapshot = coordination.clone();
    assert!(Arc::ptr_eq(&coordination.batches.ledger, &snapshot.batches.ledger));

    let batch = snapshot.seal_legacy(
        0xA,
        &[(0x3000, 2 * PAGE)],
        &[0x3001, 0x1000],
        &[(0x4000 + CHUNK, CHUNK)],
    ).unwrap().unwrap();
    assert_eq!(batch.token.state_generation, 103);
    assert_eq!(
        batch.pages().iter().map(|(page, reasons)| (*page, reasons.0)).collect::<Vec<_>>(),
        [
            (0x1000, WorkReasons::RETRY.0),
            (0x3000, WorkReasons::ZERO.0 | WorkReasons::RETRY.0),
            (0x4000, WorkReasons::ZERO.0 | WorkReasons::DIRTY.0),
        ],
    );
    let through = snapshot.batches.through().unwrap();
    batch.obsolete().unwrap();
    assert_eq!(
        coordination.batches.observe(through, 0xB),
        Ok(ClaimFrontierAction::Ready { through, required_fence: None }),
        "the parity batch remained visible after the legacy path retired it",
    );
    assert!(coordination.batches.seal(0xB, usize::MAX).unwrap().is_none());
}

fn wait_ready(fence: SparseFenceIdentity, through: u64, value: Option<u64>) -> SparseReadyReceipt {
    SparseReadyReceipt { state_generation: fence.state_generation, fence, through, required_fence: value }
}

fn wait_reservation(decision: ForegroundWaitDecision) -> ForegroundWaitReservation {
    match decision { ForegroundWaitDecision::Reserve(reservation) => reservation, _ => panic!("wait not reserved") }
}

#[test]
fn foreground_wait_pairs_out_of_order_frontier_with_exact_fence() {
    let batches = SparseBatches::with_fence(101, 501).unwrap();
    assert!(batches.add_dirty_pages([0x6_1000, 0x6_2000]));
    let first = batches.seal(1, 1).unwrap().unwrap();
    let first_token = first.token;
    let second = batches.seal(2, 1).unwrap().unwrap();
    let through = batches.through().unwrap();
    let first = first.accept().unwrap();
    second.accept().unwrap().receipt(11).unwrap();
    let waits = ForegroundWaits::new(101, 501).unwrap();
    let queue = waits.register_queue(0xA).unwrap();
    assert_eq!(waits.register_queue(0xA), Ok(queue));
    assert_eq!(batches.ready_receipt(through, 3), Err(ForegroundWaitError::NotReady));
    assert_eq!(batches.observe(through, 3), Ok(ClaimFrontierAction::WaitForReceipt(first_token)));
    first.receipt(8).unwrap();

    let ready = batches.ready_receipt(through, 3).unwrap();
    let wrong = SparseReadyReceipt { fence: SparseFenceIdentity { allocation: 502, ..ready.fence }, ..ready };
    assert!(matches!(waits.reserve(queue, wrong), Err(ForegroundWaitError::Fence)));
    let reservation = wait_reservation(waits.reserve(queue, ready).unwrap());
    assert_eq!(reservation.arm().unwrap().publish(), Ok((through, 11)));
    assert!(matches!(waits.reserve(queue, ready), Ok(ForegroundWaitDecision::Installed { through: t, value: 11 }) if t == through));
    assert!(matches!(waits.reserve(queue, wait_ready(waits.fence(), through + 1, None)),
        Ok(ForegroundWaitDecision::NoWait { through: t }) if t == through + 1));

    let other = SparseBatches::with_fence(101, 502).unwrap();
    let other_waits = ForegroundWaits::new(101, 502).unwrap();
    let other_queue = other_waits.register_queue(0xE).unwrap();
    assert!(matches!(other.ready_receipt(through, 3), Err(ForegroundWaitError::Batch(_))));
    assert!(matches!(other_waits.reserve(other_queue, ready), Err(ForegroundWaitError::Fence)));

    assert!(matches!(batches.replace_generation_with_fence(102, 501), Err(SparseBatchError::Fence)));
    let stale = batches.clone();
    let batches = batches.replace_generation_with_fence(102, 503).unwrap();
    assert_eq!(batches.ledger.lock().unwrap().fence.unwrap().allocation, 503);
    assert_eq!(stale.ready_receipt(through, 3), Err(ForegroundWaitError::Batch(SparseBatchError::StaleGeneration)))
}

#[test]
fn foreground_wait_rollbacks_are_exact_and_queue_reuse_is_stale() {
    let waits = ForegroundWaits::new(103, 601).unwrap();
    let fence = waits.fence();
    let queue = waits.register_queue(0xB).unwrap();
    let ready = wait_ready(fence, 1, Some(5));
    let abandoned = wait_reservation(waits.reserve(queue, ready).unwrap());
    let stale = abandoned.token.unwrap();
    assert!(matches!(waits.reserve(queue, ready), Err(ForegroundWaitError::Pending(token)) if token == stale));
    assert!(matches!(waits.reserve(queue, wait_ready(fence, 0, None)), Err(ForegroundWaitError::Pending(_))));
    drop(abandoned);

    let accepted = wait_reservation(waits.reserve(queue, wait_ready(fence, 2, Some(6))).unwrap()).arm().unwrap();
    let accepted_token = accepted.token.unwrap();
    accepted.rollback().unwrap();
    let newer = wait_reservation(waits.reserve(queue, wait_ready(fence, 3, Some(7))).unwrap());
    assert_eq!(waits.0.lock().unwrap().transition(accepted_token, ForegroundWaitState::Accepted, None),
        Err(ForegroundWaitError::StaleToken));
    assert!(matches!(waits.reserve(queue, ready), Err(ForegroundWaitError::Pending(token)) if token == newer.token.unwrap()));
    drop(newer);
    waits.retire_queue(queue).unwrap();
    let replacement = waits.register_queue(0xB).unwrap();
    assert!(replacement.generation > queue.generation);
    assert!(matches!(waits.reserve(queue, ready), Err(ForegroundWaitError::Queue)));
    assert!(matches!(waits.reserve(replacement, ready), Ok(ForegroundWaitDecision::Reserve(_))));
}

#[test]
fn foreground_wait_unpublished_acceptance_fails_closed() {
    let waits = ForegroundWaits::new(107, 701).unwrap();
    let queue = waits.register_queue(0xC).unwrap();
    let ready = wait_ready(waits.fence(), 1, Some(9));
    let accepted = wait_reservation(waits.reserve(queue, ready).unwrap()).arm().unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _accepted = accepted;
        panic!("after native wait acceptance");
    }));
    assert!(result.is_err());
    assert!(matches!(waits.reserve(queue, ready), Err(ForegroundWaitError::Uncertain)));
    assert!(matches!(waits.reserve(queue, wait_ready(waits.fence(), 0, None)), Err(ForegroundWaitError::Uncertain)));
}

#[test]
fn foreground_wait_generation_replacement_rejects_old_guards_and_fences() {
    let waits = ForegroundWaits::new(109, 801).unwrap();
    let queue = waits.register_queue(0xD).unwrap();
    let old_fence = waits.fence();
    let old_ready = wait_ready(old_fence, 1, Some(3));
    let old = wait_reservation(waits.reserve(queue, old_ready).unwrap());
    waits.replace_generation(109, 110, 802).unwrap();
    drop(old);
    assert!(matches!(waits.reserve(queue, old_ready), Err(ForegroundWaitError::StaleGeneration)));
    assert_eq!(waits.replace_generation(110, 109, 803), Err(ForegroundWaitError::StaleGeneration));
    assert_eq!(waits.replace_generation(110, 111, 801), Err(ForegroundWaitError::Fence));
    let current = wait_ready(waits.fence(), 1, Some(4));
    assert!(matches!(waits.reserve(queue, current), Ok(ForegroundWaitDecision::Reserve(_))));
}

fn upload_observation(page: usize, pool: (u32, u32), source_word: u64) -> UploadPageObservation {
    let mut source = ZERO_HASHES;
    source[1] = source_word;
    source[2] = source_word;
    UploadPageObservation { page, pool, hole: false, sent: Some(ZERO_HASHES), source }
}

fn coordinated_upload_fixture(
    owner: u64,
) -> (SparseBatches, CoordinatedSparseUploadPlan, UploadPageObservation, ClaimFrontierToken) {
    let batches = SparseBatches::new(71);
    assert!(batches.add_dirty_pages([0x2_1000]));
    let lease = batches.seal(owner, 1).unwrap().unwrap();
    let token = lease.token;
    let observation = upload_observation(0x2_1000, (4, 9), 0xA5);
    let plan = CoordinatedSparseUploadPlan::build(lease, 71, 7, |_| Some(observation.clone())).unwrap();
    (batches, plan, observation, token)
}

fn commit_coordinated(
    plan: CoordinatedSparseUploadPlan, observation: &UploadPageObservation,
    reservations: &UploadReservations, slot: usize, fence: u64,
) -> Result<UploadSubmissionReceipt, CoordinatedSparseUploadError<(), (), ()>> {
    plan.commit_reserved(
        71, 7, |_| Some(observation.clone()), reservations, slot, 64,
        |_, _| Ok(vec![0; 64]), |_, _| Ok(()), |_, _| {}, || Ok(fence),
    )
}

#[test]
fn shared_upload_page_builder_preserves_intent_order_and_dirty_ranges() {
    let claimed = [
        (0x1_1000, WorkReasons(WorkReasons::ZERO.0 | WorkReasons::DIRTY.0)),
        (0x1_2000, WorkReasons::RETRY),
    ];
    let first = upload_observation(0x1_1000, (2, 3), 0x91);
    let second = upload_observation(0x1_2000, (2, 3), ZERO_HASH);
    let pages = build_upload_pages(&claimed, |page| match page {
        0x1_1000 => Some(first.clone()),
        0x1_2000 => Some(second.clone()),
        _ => None,
    }).unwrap();

    assert_eq!(pages.iter().map(|page| page.page).collect::<Vec<_>>(), [0x1_1000, 0x1_2000]);
    assert!(pages[0].zero && pages[0].dirty);
    assert_eq!(pages[0].dirty_ranges, [(0x1_1000 + CHUNK, 2 * CHUNK)]);
    assert!(!pages[1].zero && pages[1].dirty);
    assert!(pages[1].dirty_ranges.is_empty(), "retry intent was lost when no chunks changed");
    assert!(build_upload_pages(&claimed, |page| {
        (page == 0x1_1000).then(|| first.clone())
    }).is_none());
}

#[test]
fn coordinated_plan_revalidates_every_sparse_page_identity() {
    let (_, plan, observation, _) = coordinated_upload_fixture(1);
    assert_eq!(plan.validate(72, 7, |_| Some(observation.clone())), Err(UploadPlanInvalid::StateGeneration));
    assert_eq!(plan.validate(71, 8, |_| Some(observation.clone())), Err(UploadPlanInvalid::MappingEpoch));
    assert_eq!(plan.validate(71, 7, |_| None), Err(UploadPlanInvalid::MissingPage));

    let mut remapped = observation.clone();
    remapped.page += TILE;
    assert_eq!(plan.validate(71, 7, |_| Some(remapped.clone())), Err(UploadPlanInvalid::Mapping));
    let mut repooled = observation.clone();
    repooled.pool.1 += 1;
    assert_eq!(plan.validate(71, 7, |_| Some(repooled.clone())), Err(UploadPlanInvalid::Mapping));
    let mut hole = observation.clone();
    hole.hole = true;
    assert_eq!(plan.validate(71, 7, |_| Some(hole.clone())), Err(UploadPlanInvalid::Mapping));
    let mut resent = observation.clone();
    resent.sent.as_mut().unwrap()[3] ^= 1;
    assert_eq!(plan.validate(71, 7, |_| Some(resent.clone())), Err(UploadPlanInvalid::SentHashes));
    let mut rewritten = observation.clone();
    rewritten.source[3] ^= 1;
    assert_eq!(plan.validate(71, 7, |_| Some(rewritten.clone())), Err(UploadPlanInvalid::SourceHashes));
}

#[test]
fn live_parity_snapshot_revalidates_concurrent_changes_and_retries() {
    let batches = SparseBatches::new(73);
    assert!(batches.add_dirty_pages([0x2_3000]));
    let lease = batches.seal(3, 1).unwrap().unwrap();
    let token = lease.token;
    let through = batches.through().unwrap();
    let observed = upload_observation(0x2_3000, (6, 11), 0xB7);
    let mut captures = 0;
    let snapshot = UploadPlanningSnapshot::capture(73, 9, lease.pages(), |_| {
        captures += 1;
        Some(observed.clone())
    }).unwrap();
    assert_eq!(captures, 1);

    // Construction consumes only the owned snapshot; no live State observation is available
    // while this work runs outside its lock.
    let plan = CoordinatedSparseUploadPlan::from_snapshot(lease, snapshot).unwrap();
    assert_eq!(plan.pages[0].source, observed.source);
    assert_eq!(plan.validate(74, 9, |_| Some(observed.clone())), Err(UploadPlanInvalid::StateGeneration));
    assert_eq!(plan.validate(73, 10, |_| Some(observed.clone())), Err(UploadPlanInvalid::MappingEpoch));
    let mut rewritten = observed.clone();
    rewritten.source[5] ^= 1;
    assert_eq!(plan.validate(73, 9, |_| Some(rewritten.clone())), Err(UploadPlanInvalid::SourceHashes));
    assert_eq!(plan.validate(73, 9, |_| Some(observed.clone())), Ok(()));

    let parity = LegacyParityUpload::Planned(plan);
    assert_eq!(
        parity.revalidate(74, 9, |_| Some(observed.clone())),
        LegacyParityRevalidation::RestartForGeneration,
    );
    assert_eq!(
        parity.revalidate(73, 10, |_| Some(observed.clone())),
        LegacyParityRevalidation::RetryCurrentGeneration,
    );
    assert_eq!(
        parity.revalidate(73, 9, |_| Some(rewritten.clone())),
        LegacyParityRevalidation::RetryCurrentGeneration,
    );
    assert_eq!(
        parity.revalidate(73, 9, |_| Some(observed.clone())),
        LegacyParityRevalidation::Ready,
    );
    assert_eq!(
        batches.observe(through, 4),
        Ok(ClaimFrontierAction::TakeOver(token)),
        "validation must not accept or publish the behavior-neutral parity lease",
    );
    parity.retry().unwrap();
    let restored = batches.seal(4, 1).unwrap().expect(
        "a stale unlocked plan did not restore its exact work for retry",
    );
    assert_eq!(restored.pages(), &[(0x2_3000, WorkReasons::DIRTY)]);
    let fallback = LegacyParityUpload::Lease {
        lease: restored,
        state_generation: 73,
        mapping_epoch: 9,
    };
    assert_eq!(
        fallback.revalidate(74, 9, |_| None),
        LegacyParityRevalidation::RestartForGeneration,
    );
    assert_eq!(
        fallback.revalidate(73, 10, |_| None),
        LegacyParityRevalidation::RetryCurrentGeneration,
    );
    fallback.retry().unwrap();
    let exact = batches.seal(5, 1).unwrap().unwrap();
    assert_eq!(exact.pages(), &[(0x2_3000, WorkReasons::DIRTY)]);
    exact.obsolete().unwrap();
}

#[test]
fn coordinated_preaccept_unwind_cancels_reservation_and_leaves_batch_visible() {
    for panic_at in ["copy", "prepare"] {
        let (batches, plan, observation, token) = coordinated_upload_fixture(1);
        let reservations = UploadReservations::new(71, 1, 256, 64);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = plan.commit_reserved(
                71, 7, |_| Some(observation.clone()), &reservations, 0, 64,
                |_, _| -> Result<Vec<u8>, ()> {
                    if panic_at == "copy" { panic!("copy panicked") }
                    Ok(vec![0; 64])
                },
                |_, _| -> Result<(), ()> {
                    if panic_at == "prepare" { panic!("prepare panicked") }
                    Ok(())
                },
                |_, _| {}, || Ok::<_, ()>(9),
            );
        }));
        assert!(result.is_err());
        assert_eq!(batches.observe(1, 9), Ok(ClaimFrontierAction::TakeOver(token)));
        let ledger = reservations.0.lock().unwrap();
        assert!(!ledger.poisoned && ledger.records.is_empty());
        assert!(ledger.slots.iter().all(Option::is_none));
    }
}

#[test]
fn coordinated_commit_orders_callbacks_and_owns_copied_staging() {
    let (_, plan, observation, _) = coordinated_upload_fixture(1);
    let reservations = UploadReservations::new(71, 1, 256, 64);
    let calls = std::cell::RefCell::new(Vec::new());
    let receipt = plan.commit_reserved(
        71, 7, |_| Some(observation.clone()), &reservations, 0, 4,
        |range, pages| {
            calls.borrow_mut().push("copy");
            assert_eq!(range, UploadRingRange { start: 0, end: 4 });
            assert_eq!(pages[0].page, observation.page);
            Ok::<_, ()>(vec![1, 2, 3, 4])
        },
        |staging, _| {
            calls.borrow_mut().push("prepare");
            assert_eq!(&*staging.bytes, &[1, 2, 3, 4]);
            Ok::<_, ()>(())
        },
        |staging, _| {
            calls.borrow_mut().push("execute");
            assert_eq!(&*staging.bytes, &[1, 2, 3, 4]);
        },
        || { calls.borrow_mut().push("signal"); Ok::<_, ()>(9) },
    ).unwrap();
    assert_eq!(&*calls.borrow(), &["copy", "prepare", "execute", "signal"]);
    assert_eq!(reservations.complete(receipt), Ok(4));
}

#[test]
fn coordinated_plan_preaccept_failures_stay_visible_and_takeover_revokes() {
    for failure in ["validate", "reservation generation", "reserve", "copy", "size", "prepare"] {
        let (batches, plan, observation, token) = coordinated_upload_fixture(1);
        let reservations = UploadReservations::new(if failure == "reservation generation" { 72 } else { 71 }, 1, 256, 64);
        let occupied = (failure == "reserve").then(|| reservations.reserve(0, 64).unwrap());
        let result = plan.commit_reserved(
            if failure == "validate" { 72 } else { 71 }, 7, |_| Some(observation.clone()),
            &reservations, 0, 64,
            |_, _| if failure == "copy" { Err("copy") } else { Ok(vec![0; if failure == "size" { 63 } else { 64 }]) },
            |_, _| if failure == "prepare" { Err("prepare") } else { Ok(()) },
            |_, _| {}, || Ok::<_, &'static str>(9),
        );
        let expected = match failure {
            "validate" => matches!(result, Err(CoordinatedSparseUploadError::Invalid(UploadPlanInvalid::StateGeneration))),
            "reservation generation" => matches!(result, Err(CoordinatedSparseUploadError::Reserve(UploadReservationError::StaleGeneration))),
            "reserve" => matches!(result, Err(CoordinatedSparseUploadError::Reserve(UploadReservationError::SlotBusy))),
            "copy" => matches!(result, Err(CoordinatedSparseUploadError::Copy("copy"))),
            "size" => matches!(result, Err(CoordinatedSparseUploadError::StagingSize)),
            _ => matches!(result, Err(CoordinatedSparseUploadError::Prepare("prepare"))),
        };
        assert!(expected, "wrong {failure} boundary result");
        assert_eq!(batches.observe(1, 9), Ok(ClaimFrontierAction::TakeOver(token)));
        assert!(!reservations.0.lock().unwrap().poisoned);
        drop(occupied);
    }

    let (batches, stale, observation, token) = coordinated_upload_fixture(1);
    let replacement = batches.take_over(token, 2).unwrap();
    let result = commit_coordinated(stale, &observation, &UploadReservations::new(71, 1, 256, 64), 0, 9);
    assert!(matches!(result, Err(CoordinatedSparseUploadError::Accept(
        SparseBatchError::Frontier(ClaimFrontierError::StaleToken)
    ))));
    assert_eq!(replacement.pages()[0].0, 0x2_1000);
}

#[test]
fn coordinated_submit_then_panic_poisons_both_generations() {
    let (batches, plan, observation, _) = coordinated_upload_fixture(1);
    let reservations = UploadReservations::new(71, 1, 256, 64);
    let submitted = std::cell::Cell::new(false);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = plan.commit_reserved(
            71, 7, |_| Some(observation.clone()), &reservations, 0, 64,
            |_, _| Ok::<_, ()>(vec![0; 64]), |_, _| Ok::<_, ()>(()),
            |_, _| { submitted.set(true); panic!("execute panicked after submit") },
            || Ok::<_, ()>(9),
        );
    }));
    assert!(result.is_err() && submitted.get());
    assert!(reservations.0.lock().unwrap().poisoned);
    assert_eq!(batches.through(), Err(SparseBatchError::Poisoned));

    let (batches, plan, observation, _) = coordinated_upload_fixture(1);
    let reservations = UploadReservations::new(71, 1, 256, 64);
    let result = plan.commit_reserved(
        71, 7, |_| Some(observation.clone()), &reservations, 0, 64,
        |_, _| Ok::<_, ()>(vec![0; 64]), |_, _| Ok::<_, ()>(()), |_, _| {}, || Err::<u64, _>("signal"),
    );
    assert!(matches!(result, Err(CoordinatedSparseUploadError::Signal("signal"))));
    assert!(reservations.0.lock().unwrap().poisoned);
    assert_eq!(batches.through(), Err(SparseBatchError::Poisoned));

    let (batches, plan, observation, _) = coordinated_upload_fixture(1);
    let reservations = UploadReservations::new(71, 1, 256, 64);
    assert!(matches!(commit_coordinated(plan, &observation, &reservations, 0, 0),
        Err(CoordinatedSparseUploadError::PublishReservation(UploadReservationError::State))));
    assert!(reservations.0.lock().unwrap().poisoned);
    assert_eq!(batches.through(), Err(SparseBatchError::Poisoned));
}

#[test]
fn coordinated_frontier_publication_failure_quarantines_submitted_reservation() {
    let (batches, plan, _, _) = coordinated_upload_fixture(1);
    let lease = plan.lease.unwrap();
    let batch = lease.accept().unwrap();
    let reservations = UploadReservations::new(71, 1, 256, 64);
    let reservation = reservations.reserve(0, 64).unwrap();
    let mut accepted = AcceptedCoordinatedUpload::new(reservation, batch);
    let receipt = accepted.reservation.take().unwrap().publish_after_accept(13).unwrap();
    accepted.batch_ledger.lock().unwrap().bindings.remove(&accepted.batch_token.epoch);
    assert_eq!(accepted.batch.take().unwrap().receipt(13), Err(SparseBatchError::Corrupt));
    drop(accepted);
    let ledger = reservations.0.lock().unwrap();
    assert!(ledger.poisoned);
    assert_eq!(ledger.records[&receipt.token.serial].state, UploadReservationState::Poisoned);
    drop(ledger);
    let ledger = batches.ledger.lock().unwrap();
    assert!(ledger.poisoned && ledger.work.claims.is_empty() && ledger.work.owners.is_empty());
    assert!(ledger.bindings.is_empty());
}

#[test]
fn a_prior_poison_does_not_leave_later_accepted_work_owned() {
    let batches = SparseBatches::new(71);
    assert!(batches.add_dirty_pages([0x3_1000, 0x3_2000]));
    let first = batches.seal(1, 1).unwrap().unwrap().accept().unwrap();
    let second = batches.seal(2, 1).unwrap().unwrap().accept().unwrap();
    let reservations = UploadReservations::new(71, 2, 256, 64);
    let first = AcceptedCoordinatedUpload::new(reservations.reserve(0, 64).unwrap(), first);
    let second = AcceptedCoordinatedUpload::new(reservations.reserve(1, 64).unwrap(), second);
    drop(first);
    assert!(matches!(second.publish(17), Err(CoordinatedPublishError::Batch(SparseBatchError::Poisoned))));
    let ledger = batches.ledger.lock().unwrap();
    assert!(ledger.poisoned && ledger.work.claims.is_empty() && ledger.work.owners.is_empty());
    assert!(ledger.bindings.is_empty());
    drop(ledger);
    let reservations = reservations.0.lock().unwrap();
    assert!(reservations.poisoned && reservations.records.values().all(|r| r.state == UploadReservationState::Poisoned));
}

#[test]
fn coordinated_receipts_publish_exact_out_of_order_fence_prefix() {
    let batches = SparseBatches::new(71);
    assert!(batches.add_dirty_pages([0x2_1000, 0x2_2000]));
    let observation = |page| upload_observation(page, (4, 9), 0xA5);
    let first_lease = batches.seal(1, 1).unwrap().unwrap();
    let first_token = first_lease.token;
    let second_lease = batches.seal(2, 1).unwrap().unwrap();
    let through = batches.through().unwrap();
    let first = CoordinatedSparseUploadPlan::build(first_lease, 71, 7, |page| Some(observation(page))).unwrap();
    let second = CoordinatedSparseUploadPlan::build(second_lease, 71, 7, |page| Some(observation(page))).unwrap();
    let reservations = UploadReservations::new(71, 2, 256, 64);
    let second_receipt = commit_coordinated(second, &observation(0x2_2000), &reservations, 1, 11).unwrap();
    assert_eq!(batches.observe(through, 3), Ok(ClaimFrontierAction::TakeOver(first_token)));
    let first_receipt = commit_coordinated(first, &observation(0x2_1000), &reservations, 0, 8).unwrap();
    assert_eq!(batches.observe(through, 3), Ok(ClaimFrontierAction::Ready { through, required_fence: Some(11) }));
    assert_eq!(reservations.complete(first_receipt), Ok(0));
    assert_eq!(reservations.complete(second_receipt), Ok(128));
}

#[test]
fn seal_legacy_is_gated_off_by_default_and_opt_in_via_env() {
    assert!(!seal_legacy_enabled_for(None), "seal_legacy parity path must default off in production");
    assert!(!seal_legacy_enabled_for(Some("")));
    assert!(!seal_legacy_enabled_for(Some("0")));
    assert!(!seal_legacy_enabled_for(Some("false")));
    assert!(seal_legacy_enabled_for(Some("1")));
    assert!(seal_legacy_enabled_for(Some(" 1 ")));
}

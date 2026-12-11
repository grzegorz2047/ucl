use super::*;

#[test]
fn upload_reservations_reclaim_only_a_contiguous_retired_prefix() {
    let reservations = UploadReservations::new(41, 2, 256, 64);
    let first = reservations.reserve(0, 80).unwrap();
    let second = reservations.reserve(1, 80).unwrap();
    assert_eq!(first.range(), UploadRingRange { start: 0, end: 80 });
    assert_eq!(second.range(), UploadRingRange { start: 128, end: 208 });
    let first = first.submit(5).unwrap();
    let second = second.submit(6).unwrap();

    assert_eq!(reservations.complete(second), Ok(0), "later retirement crossed an older owner");
    assert!(matches!(reservations.reserve(1, 64), Err(UploadReservationError::Full)));
    assert_eq!(reservations.complete(first), Ok(208));

    let wrapped = reservations.reserve(1, 64).unwrap();
    assert_eq!(wrapped.range(), UploadRingRange { start: 256, end: 320 });
    assert_eq!(wrapped.submit(7).and_then(|receipt| reservations.complete(receipt)), Ok(320));
}

#[test]
fn an_empty_ring_discards_tail_padding_before_a_full_capacity_reservation() {
    let reservations = UploadReservations::new(42, 1, 256, 64);
    drop(reservations.reserve(0, 64).unwrap());
    {
        let ledger = reservations.0.lock().unwrap();
        assert_eq!((ledger.cursor, ledger.reclaimed), (64, 64));
    }

    let full = reservations.reserve(0, 256).unwrap();
    assert_eq!(full.range(), UploadRingRange { start: 256, end: 512 });
    let ledger = reservations.0.lock().unwrap();
    assert_eq!((ledger.cursor, ledger.reclaimed), (512, 256));
}

#[test]
fn failed_empty_ring_reservation_does_not_publish_boundary_normalization() {
    let mut ledger = UploadReservationLedger::new(42, 1, 256, 64);
    let token = ledger.reserve(42, 0, 64).unwrap().0;
    assert_eq!(ledger.cancel(token), Ok(64));
    ledger.next_serial = u64::MAX;

    assert!(matches!(ledger.reserve(42, 0, 256), Err(UploadReservationError::Exhausted)));
    assert_eq!((ledger.cursor, ledger.reclaimed), (64, 64));
    assert_eq!(ledger.next_serial, u64::MAX);
    assert!(ledger.order.is_empty());
    assert!(ledger.records.is_empty());
    assert!(ledger.slots[0].is_none());
}

#[test]
fn cancelling_an_older_reservation_never_rewinds_newer_ring_work() {
    let reservations = UploadReservations::new(43, 3, 512, 64);
    let first = reservations.reserve(0, 64).unwrap();
    let middle = reservations.reserve(1, 64).unwrap();
    let third = reservations.reserve(2, 64).unwrap();
    let middle_token = middle.token.unwrap();
    drop(middle);
    assert_eq!(reservations.0.lock().unwrap().reclaimed, 0);

    let later = reservations.reserve(1, 64).unwrap();
    assert!(later.range().start >= third.range().end, "a cancellation rewound across newer work");
    drop(first);
    assert_eq!(reservations.0.lock().unwrap().reclaimed, 128);
    assert_eq!(reservations.0.lock().unwrap().cancel(middle_token), Err(UploadReservationError::Missing));

    let third = third.submit(8).unwrap();
    assert_eq!(reservations.complete(UploadSubmissionReceipt { fence: 9, ..third }), Err(UploadReservationError::Fence));
    assert_eq!(reservations.complete(third), Ok(192));
    drop(later);
    assert_eq!(reservations.0.lock().unwrap().reclaimed, 256);
}

#[test]
fn dropped_reservation_cancels_exactly_it_and_signal_failure_poisons_reuse() {
    let reservations = UploadReservations::new(47, 2, 256, 64);
    let abandoned = reservations.reserve(0, 64).unwrap();
    let stale = abandoned.token.unwrap();
    drop(abandoned);
    assert_eq!(reservations.0.lock().unwrap().reclaimed, 64);
    assert_eq!(reservations.0.lock().unwrap().cancel(stale), Err(UploadReservationError::Missing));

    let poisoned = reservations.reserve(0, 64).unwrap();
    poisoned.poison().unwrap();
    let ledger = reservations.0.lock().unwrap();
    assert!(ledger.poisoned);
    assert_eq!(ledger.slots[0], Some(2), "poison released an allocator with untracked GPU work");
    drop(ledger);
    assert!(matches!(reservations.reserve(1, 64), Err(UploadReservationError::Poisoned)));
}

#[test]
fn upload_reservation_bounds_generation_and_monotonic_overflow_fail_closed() {
    let mut ledger = UploadReservationLedger::new(53, 1, 256, 64);
    assert!(matches!(ledger.reserve(52, 0, 64), Err(UploadReservationError::StaleGeneration)));
    assert!(matches!(ledger.reserve(53, 1, 0), Err(UploadReservationError::Slot)));
    assert!(matches!(ledger.reserve(53, 0, 0), Err(UploadReservationError::Empty)));
    assert!(matches!(ledger.reserve(53, 0, 257), Err(UploadReservationError::TooLarge)));

    ledger.cursor = u64::MAX - 31;
    assert!(matches!(ledger.reserve(53, 0, 64), Err(UploadReservationError::Exhausted)));
    ledger.cursor = 0;
    ledger.next_serial = u64::MAX;
    assert!(matches!(ledger.reserve(53, 0, 64), Err(UploadReservationError::Exhausted)));
    assert!(ledger.records.is_empty());
    assert!(ledger.order.is_empty());
    assert!(ledger.slots[0].is_none());
}

#[test]
fn a_failed_title_queue_wait_rolls_back_only_its_reservation() {
    let mut waited = FxHashMap::from_iter([(1, 4), (2, 7)]);
    assert!(reserve_queue_wait(&mut waited, 1, 5));
    rollback_queue_wait(&mut waited, 1, 5, Some(4));
    assert_eq!(waited, FxHashMap::from_iter([(1, 4), (2, 7)]));
    rollback_queue_wait(&mut waited, 1, 9, None);
    assert_eq!(waited.get(&1), Some(&4), "a stale failure changed a newer reservation");
}

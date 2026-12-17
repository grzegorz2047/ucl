#![cfg(feature = "t-core-host")]
use super::{
    record_fresh_creation, PersistenceCounters, PersistenceOutcome, PersistenceSnapshot,
};
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn every_fresh_creation_has_one_persistence_outcome() {
    let created = AtomicUsize::new(0);
    let counters = PersistenceCounters::default();
    record_fresh_creation(None, &created, &counters);
    assert_eq!(
        created.load(Ordering::Relaxed),
        0,
        "a failed native creation has no persistence outcome",
    );
    for outcome in [
        PersistenceOutcome::Saved,
        PersistenceOutcome::BlobUnavailable,
        PersistenceOutcome::Disabled,
        PersistenceOutcome::WriteFailed,
        PersistenceOutcome::WriteFailed,
    ] {
        record_fresh_creation(Some(outcome), &created, &counters);
    }
    let snapshot = counters.snapshot();
    assert_eq!(snapshot, PersistenceSnapshot {
        saved: 1,
        blob_unavailable: 1,
        disabled: 1,
        write_failed: 2,
    });
    assert_eq!(snapshot.total(), 5);
    assert_eq!(snapshot.total(), created.load(Ordering::Relaxed));
}

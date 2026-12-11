//! What is counted of pipelines kept in the cache or made again.
use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PersistenceOutcome {
    Saved,
    BlobUnavailable,
    Disabled,
    WriteFailed,
}

#[derive(Default)]
pub(super) struct PersistenceCounters {
    saved: AtomicUsize,
    blob_unavailable: AtomicUsize,
    disabled: AtomicUsize,
    write_failed: AtomicUsize,
}

#[derive(Debug, Default, Eq, PartialEq)]
pub(super) struct PersistenceSnapshot {
    pub(super) saved: usize,
    pub(super) blob_unavailable: usize,
    pub(super) disabled: usize,
    pub(super) write_failed: usize,
}

impl PersistenceCounters {
    fn note(&self, outcome: PersistenceOutcome) {
        let counter = match outcome {
            PersistenceOutcome::Saved => &self.saved,
            PersistenceOutcome::BlobUnavailable => &self.blob_unavailable,
            PersistenceOutcome::Disabled => &self.disabled,
            PersistenceOutcome::WriteFailed => &self.write_failed,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn snapshot(&self) -> PersistenceSnapshot {
        PersistenceSnapshot {
            saved: self.saved.load(Ordering::Relaxed),
            blob_unavailable: self.blob_unavailable.load(Ordering::Relaxed),
            disabled: self.disabled.load(Ordering::Relaxed),
            write_failed: self.write_failed.load(Ordering::Relaxed),
        }
    }
}

impl PersistenceSnapshot {
    pub(super) fn total(&self) -> usize {
        self.saved + self.blob_unavailable + self.disabled + self.write_failed
    }
}

pub(super) fn record_fresh_creation(
    outcome: Option<PersistenceOutcome>, created: &AtomicUsize, persistence: &PersistenceCounters,
) {
    let Some(outcome) = outcome else { return };
    created.fetch_add(1, Ordering::Relaxed);
    persistence.note(outcome);
}

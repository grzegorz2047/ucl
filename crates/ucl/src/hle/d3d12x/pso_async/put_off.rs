//! Calls put off to the submit because their pipeline is not built: what became of them, and the line of them.
use super::*;

/// What became of a call put off to the submit (`list_x::defer`), for the line of them
/// (`put_off_line`).
#[derive(Clone, Copy)]
pub(in crate::hle::d3d12x) enum PutOff {
    /// put off: its list split around it
    Deferred,
    /// its pipeline would have been waited for, but the list could not be split (no room for
    /// more segments, a predicated or bundle list, one that is no title list, `UCL_ALLOC_SWAP=0`):
    /// waited in the call
    Refused,
    /// recorded at a submit with its pipeline built
    Recorded,
    /// recorded at a submit, but its pipeline's build failed or ran out of its budget: skipped
    Skipped,
    /// not recorded at the submit (no allocator of the list's own, its Reset failed)
    Dropped,
}

static PUT_OFF: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];
/// pipelines a put-off call needed (`need_by_submit`)
pub(super) static NEEDED_MADE: AtomicUsize = AtomicUsize::new(0);
/// waits at a submit for the pipelines of its put-off calls: count, µs
pub(super) static SUBMIT_WAITS: AtomicU64 = AtomicU64::new(0);
pub(super) static SUBMIT_WAIT_US: AtomicU64 = AtomicU64::new(0);
/// Number of submits currently blocked waiting for a put-off pipeline build.
pub(super) static SUBMITS_HELD: AtomicUsize = AtomicUsize::new(0);

pub(super) fn submits_held() -> usize {
    SUBMITS_HELD.load(Ordering::Acquire)
}

pub(in crate::hle::d3d12x) fn note_put_off(what: PutOff) {
    PUT_OFF[what as usize].fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    PUT_OFF_HERE.with(|n| n[what as usize].set(n[what as usize].get() + 1));
    start_stats();
}

thread_local! {
    /// this thread records the put-off calls of a submit (`at_submit`)
    static AT_SUBMIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static INDIRECT_FOLLOWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While it lives this thread records a submit's put-off calls: its waits for their pipelines
/// are the submit's (`put_off_line`).
pub(in crate::hle::d3d12x) struct AtSubmit(bool, bool);

pub(in crate::hle::d3d12x) fn at_submit() -> AtSubmit {
    AtSubmit(AT_SUBMIT.with(|a| a.replace(true)), INDIRECT_FOLLOWS.with(|v| v.replace(false)))
}

impl AtSubmit {
    pub(in crate::hle::d3d12x) fn indirect_follows(&mut self, follows: bool) {
        INDIRECT_FOLLOWS.with(|v| v.set(follows));
    }
}

pub(super) fn producer_candidate() -> bool {
    INDIRECT_FOLLOWS.with(|v| v.get())
}

impl Drop for AtSubmit {
    fn drop(&mut self) {
        AT_SUBMIT.with(|a| a.set(self.0));
        INDIRECT_FOLLOWS.with(|v| v.set(self.1));
    }
}

pub(in crate::hle::d3d12x) fn is_at_submit() -> bool {
    AT_SUBMIT.with(|a| a.get())
}

#[cfg(test)]
thread_local! {
    static PUT_OFF_HERE: [std::cell::Cell<usize>; 5] = const { [const { std::cell::Cell::new(0) }; 5] };
}

/// How many put-off calls of this thread came to `what` so far (other tests put calls off too).
#[cfg(test)]
pub(in crate::hle::d3d12x) fn put_off_count(what: PutOff) -> usize {
    PUT_OFF_HERE.with(|n| n[what as usize].get())
}

/// What the line of put-off calls (`put_off_line`) shows.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(super) struct PutOffStats {
    /// by `PutOff`
    pub(super) calls: [usize; 5],
    pub(super) needed: usize,
    /// waits at submits: (count, µs)
    pub(super) waits: (u64, u64),
    /// the most segments a title list's recording had (`title_list::segments_peak`)
    pub(super) segments: usize,
}

pub(super) fn put_off_stats() -> PutOffStats {
    PutOffStats {
        calls: std::array::from_fn(|k| PUT_OFF[k].load(Ordering::Relaxed)),
        needed: NEEDED_MADE.load(Ordering::Relaxed),
        waits: (SUBMIT_WAITS.load(Ordering::Relaxed), SUBMIT_WAIT_US.load(Ordering::Relaxed)),
        segments: super::super::title_list::segments_peak(),
    }
}

/// The line of calls put off to the submit for `now` when it changed since `last` (written 2 s
/// before) and some call was put off or would have been: how many, what became of them at the
/// submits, the pipelines they needed, and how long submits stood in their waits for them.
/// (A thread that waits never builds the pipeline itself here: a foreground worker does.)
pub(super) fn put_off_line(now: &PutOffStats, last: &PutOffStats) -> Option<String> {
    let c = |k: PutOff| now.calls[k as usize];
    if now == last || c(PutOff::Deferred) + c(PutOff::Refused) == 0 {
        return None;
    }
    Some(format!(
        "D3D12.X: put-off dispatches: {} put off to the submit ({} in 2 s), {} waited in the call (no split); at submits {} recorded, {} skipped (build failed or late), {} dropped; {} pipelines needed by a submit; submits waited {} ms for them in 2 s ({} waits; {} ms so far); at most {} segments in a recording",
        c(PutOff::Deferred),
        c(PutOff::Deferred) - last.calls[PutOff::Deferred as usize],
        c(PutOff::Refused),
        c(PutOff::Recorded),
        c(PutOff::Skipped),
        c(PutOff::Dropped),
        now.needed,
        (now.waits.1 - last.waits.1) / 1000,
        now.waits.0 - last.waits.0,
        now.waits.1 / 1000,
        now.segments,
    ))
}

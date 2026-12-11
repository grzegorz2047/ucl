//! Two-pass records shared between direct queues: when they are, the marks of a submit, and the budget of waits for them.
use super::*;

/// Default number of two-pass record-holding lists that must go to a single queue on a device
/// before the device enables its shared 32 MiB record buffer when the title's direct-queue count
/// is unknown (0) or greater than 1. When exactly one title DIRECT queue has been seen, sharing
/// starts from the first eligible draw (`share_after_for`).
pub(super) const SHARE_AFTER_DEFAULT: u32 = 256;
/// Wait backoff after a shared buffer creation refusal or error before retrying.
pub(super) const SHARED_RETRY_BACKOFF: std::time::Duration = std::time::Duration::from_millis(250);
/// Per-submit CPU wait ceiling when a pre-recorded shared list hits another queue's pending mark.
pub(super) const SHARED_WAIT_LIMIT_DEFAULT: std::time::Duration = std::time::Duration::from_millis(2000);
/// Process-wide total CPU wait budget (µs) for cross-queue shared-buffer waits (5000 ms).
const SHARED_WAIT_TOTAL_DEFAULT_US: u64 = 5_000_000;

pub(super) enum SharedMark {
    Done(ID3D12Fence, u64),
    /// `ExecuteCommandLists` ran on this queue, then completion marking failed. Counts as pending
    /// for every other queue until replaced by a later successful mark on this same queue or
    /// device removal.
    Unknown,
}

pub(super) struct Shared {
    pub(super) buf: TwoPassBuf,
    pub(super) va: u64,
    pub(super) off: AtomicBool,
    pub(super) off_logged: AtomicBool,
    /// Bumped whenever `marks` is updated so a waiter on `Unknown` notices replacement promptly.
    pub(super) marks_gen: AtomicU64,
    /// One entry per queue that submitted a list holding this shared buffer.
    /// Lock order: queue lease -> `marks` -> `alloc_pool::STATE`.
    /// Recording threads never lock `marks`.
    pub(super) marks: Mutex<Vec<(usize, SharedMark)>>,
}

pub(super) enum SharedBufSlot {
    Ready(Arc<Shared>),
    RetryAfter(std::time::Instant),
}

#[derive(Default)]
pub(super) struct DeviceShareState {
    owner: Option<usize>,
    pub(super) seen: u32,
    pub(super) off: bool,
    off_logged: bool,
    pub(super) buf: Option<SharedBufSlot>,
}

pub(super) static SHARED: Mutex<Option<HashMap<usize, DeviceShareState>>> = Mutex::new(None);
static SHARED_UNKNOWN_COUNT: AtomicU64 = AtomicU64::new(0);
pub(super) static SHARED_WAIT_BUDGET_US: AtomicU64 = AtomicU64::new(SHARED_WAIT_TOTAL_DEFAULT_US);
pub(super) static SHARED_WAIT_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
/// Monotonic process-wide count of the title's DIRECT queues ever seen (at creation or first
/// submit). Never decremented on release: a released queue can still have GPU work in flight and
/// its address can later be reused.
pub(super) static DIRECT_QUEUES_SEEN: AtomicU32 = AtomicU32::new(0);
/// Currently live title DIRECT queue addresses already counted in `DIRECT_QUEUES_SEEN`, so a
/// queue counted at creation is not counted again at its first submit.
static COUNTED_DIRECT_QUEUES: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
#[cfg(test)]
pub(super) static SHARED_WAIT_POLLS_FOR_TEST: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
thread_local! {
    pub(super) static DIRECT_QUEUES_OVERRIDE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    pub(super) static TWO_PASS_CAP_OVERRIDE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

pub(super) fn share_after_for(direct_queues: u32) -> u32 {
    if direct_queues == 1 {
        0
    } else {
        SHARE_AFTER_DEFAULT
    }
}

pub(super) fn direct_queues_seen() -> u32 {
    #[cfg(test)]
    if let Some(n) = DIRECT_QUEUES_OVERRIDE.with(|c| c.get()) {
        return n;
    }
    DIRECT_QUEUES_SEEN.load(Ordering::Acquire)
}

fn saturating_inc_direct_queues() {
    let mut cur = DIRECT_QUEUES_SEEN.load(Ordering::Acquire);
    while cur < u32::MAX {
        match DIRECT_QUEUES_SEEN.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return,
            Err(now) => cur = now,
        }
    }
}

/// Count a newly created title DIRECT queue before the caller receives it. Internal UCL queues
/// created inside `title_textures::own_work` are excluded so they never raise the count above 1.
pub(in crate::hle::d3d12x) fn note_title_direct_queue_created(queue: usize, ty: D3D12_COMMAND_LIST_TYPE) {
    if queue == 0 || ty != D3D12_COMMAND_LIST_TYPE_DIRECT || super::super::title_textures::is_own_work() {
        return;
    }
    {
        let mut g = COUNTED_DIRECT_QUEUES.lock().unwrap();
        g.get_or_insert_with(HashSet::new).insert(queue);
    }
    saturating_inc_direct_queues();
}

/// Count a title DIRECT queue first seen at submission if it did not pass through `creator!`.
pub(in crate::hle::d3d12x) fn note_title_direct_queue_seen(queue: usize, ty: D3D12_COMMAND_LIST_TYPE) {
    if queue == 0 || ty != D3D12_COMMAND_LIST_TYPE_DIRECT || super::super::title_textures::is_own_work() {
        return;
    }
    let newly_seen = {
        let mut g = COUNTED_DIRECT_QUEUES.lock().unwrap();
        g.get_or_insert_with(HashSet::new).insert(queue)
    };
    if newly_seen {
        saturating_inc_direct_queues();
    }
}

/// Remove a released queue address from the live deduplication set without lowering
/// `DIRECT_QUEUES_SEEN`.
pub(in crate::hle::d3d12x) fn forget_counted_direct_queue(queue: usize) {
    if queue == 0 {
        return;
    }
    let mut g = COUNTED_DIRECT_QUEUES.lock().unwrap();
    if let Some(set) = g.as_mut() {
        set.remove(&queue);
    }
}

/// `UCL_TWO_PASS_SHARED=0` turns off the device-shared 32 MiB two-pass record buffer (read once).
pub(super) fn two_pass_shared() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("UCL_TWO_PASS_SHARED").is_ok_and(|v| v.trim() == "0"))
}

/// Atomically reserve up to `want_us` microseconds from the process-wide wait budget before
/// dropping `marks`, so concurrent submits on different queues cannot each spend the same
/// remaining time.
fn reserve_budget_us(budget_us: &AtomicU64, want_us: u64) -> u64 {
    if want_us == 0 {
        return 0;
    }
    let mut cur = budget_us.load(Ordering::Acquire);
    loop {
        if cur == 0 {
            return 0;
        }
        let take = cur.min(want_us);
        let next = cur - take;
        match budget_us.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return take,
            Err(now) => cur = now,
        }
    }
}

pub(super) struct SharedWaitBudgetLease<'a> {
    budget_us: &'a AtomicU64,
    reserved_us: u64,
    pub(super) remaining: std::time::Duration,
    polled_total: std::time::Duration,
}

impl<'a> SharedWaitBudgetLease<'a> {
    pub(super) fn reserve(budget_us: &'a AtomicU64, want_us: u64) -> Option<Self> {
        let reserved_us = reserve_budget_us(budget_us, want_us);
        (reserved_us > 0).then(|| Self {
            budget_us,
            reserved_us,
            remaining: std::time::Duration::from_micros(reserved_us),
            polled_total: std::time::Duration::ZERO,
        })
    }

    pub(super) fn record_poll(&mut self, polled: std::time::Duration) {
        self.remaining = self.remaining.saturating_sub(polled);
        self.polled_total += polled;
    }

    pub(super) fn finish(self) -> std::time::Duration {
        self.polled_total
    }
}

impl Drop for SharedWaitBudgetLease<'_> {
    fn drop(&mut self) {
        if self.reserved_us > 0 {
            let spent_us = self.polled_total.as_micros().min(self.reserved_us as u128) as u64;
            let refund = self.reserved_us.saturating_sub(spent_us);
            self.reserved_us = 0;
            if refund > 0 {
                self.budget_us.fetch_add(refund, Ordering::AcqRel);
            }
        }
    }
}

pub(super) fn dec_shared_unknown_count() {
    let mut cur = SHARED_UNKNOWN_COUNT.load(Ordering::Acquire);
    while cur > 0 {
        match SHARED_UNKNOWN_COUNT.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return,
            Err(now) => cur = now,
        }
    }
}

pub(super) unsafe fn shared_device_removed(shared: &Shared) -> bool {
    let mut dev: Option<ID3D12Device> = None;
    shared.buf.res.GetDevice(&mut dev).is_ok() && dev.is_some_and(|d| d.GetDeviceRemovedReason().is_err())
}

pub(super) fn log_shared_disabled_second_queue(owner: usize, foreign: usize) {
    crate::xlog_info!(
        "D3D12.X: shared two-pass record buffer disabled after second queue q{} (type {}) received two-pass work (first queue q{}, type {})",
        super::super::list_x::queue_id(foreign),
        super::super::list_x::queue_type_str(foreign),
        super::super::list_x::queue_id(owner),
        super::super::list_x::queue_type_str(owner),
    );
}

/// Record that a submitted command list holding two-pass records on `dev` went to `queue`.
/// When the title's direct-queue count is unknown (0) or greater than 1, sharing stays off until
/// `SHARE_AFTER_DEFAULT` such lists go to one queue; when exactly one title DIRECT queue has been
/// seen, sharing starts from the first eligible draw (`share_after_for`). In either case sharing
/// stops permanently for the device at the first list submitted on any second queue (whether the
/// first queue is idle or busy, and whether the list used the shared buffer or a private one).
pub(super) fn note_two_pass_queue_use(dev: usize, queue: usize) {
    if dev == 0 || queue == 0 {
        return;
    }
    let log_pair = {
        let mut g = SHARED.lock().unwrap();
        let entry = g.get_or_insert_with(HashMap::new).entry(dev).or_default();
        match entry.owner {
            None => {
                entry.owner = Some(queue);
                entry.seen = 1;
                None
            }
            Some(owner) if owner == queue => {
                entry.seen = entry.seen.saturating_add(1);
                None
            }
            Some(owner) => {
                entry.off = true;
                let already_logged = match entry.buf.as_ref() {
                    Some(SharedBufSlot::Ready(sh)) => {
                        sh.off.store(true, Ordering::Release);
                        sh.off_logged.swap(true, Ordering::AcqRel)
                    }
                    _ => false,
                };
                if !entry.off_logged && !already_logged {
                    entry.off_logged = true;
                    Some((owner, queue))
                } else {
                    entry.off_logged = true;
                    None
                }
            }
        }
    };
    if let Some((owner, foreign)) = log_pair {
        log_shared_disabled_second_queue(owner, foreign);
    }
}

pub(super) fn record_shared_mark(marks: &mut Vec<(usize, SharedMark)>, queue: usize, next: SharedMark) {
    if let Some((_, existing)) = marks.iter_mut().find(|(q, _)| *q == queue) {
        match (existing, next) {
            (SharedMark::Done(ef, ev), SharedMark::Done(nf, nv)) if ef.as_raw() == nf.as_raw() => {
                *ev = (*ev).max(nv);
            }
            (slot @ SharedMark::Unknown, SharedMark::Done(nf, nv)) => {
                *slot = SharedMark::Done(nf, nv);
                dec_shared_unknown_count();
            }
            (slot @ SharedMark::Done(..), SharedMark::Done(nf, nv)) => {
                *slot = SharedMark::Done(nf, nv);
            }
            (slot @ SharedMark::Done(..), SharedMark::Unknown) => {
                *slot = SharedMark::Unknown;
                SHARED_UNKNOWN_COUNT.fetch_add(1, Ordering::Release);
            }
            (SharedMark::Unknown, SharedMark::Unknown) => {}
        }
    } else {
        if matches!(next, SharedMark::Unknown) {
            SHARED_UNKNOWN_COUNT.fetch_add(1, Ordering::Release);
        }
        marks.push((queue, next));
    }
}

/// Replace any `SharedMark::Unknown` left by a prior failed mark on `queue` with a later
/// successful mark on that same queue (which covers all earlier work of `queue`).
pub(in crate::hle::d3d12x) fn resolve_shared_unknown_mark(queue: usize, fence: &ID3D12Fence, value: u64) {
    if queue == 0 || SHARED_UNKNOWN_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let shared_list: Vec<Arc<Shared>> = {
        let g = SHARED.lock().unwrap();
        let Some(m) = g.as_ref() else { return };
        m.values()
            .filter_map(|e| match &e.buf {
                Some(SharedBufSlot::Ready(sh)) => Some(Arc::clone(sh)),
                _ => None,
            })
            .collect()
    };
    for sh in shared_list {
        let mut marks = sh.marks.lock().unwrap();
        if let Some((_, slot)) = marks.iter_mut().find(|(q, m)| *q == queue && matches!(m, SharedMark::Unknown)) {
            *slot = SharedMark::Done(fence.clone(), value);
            dec_shared_unknown_count();
            sh.marks_gen.fetch_add(1, Ordering::Release);
        }
    }
}

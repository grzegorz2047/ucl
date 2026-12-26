//! What the DirectStorage queues hold when nothing was read for a while: a title that stands on
//! its loading screen waits either for a queue (entries never submitted, a batch that does not
//! end, a status nobody told) or for something of its own. Only the activity thread asks.

use super::*;
use std::sync::Weak;

static QUEUES: Mutex<Vec<Weak<QueueInner>>> = Mutex::new(Vec::new());
/// Statuses, fence signals and events the queues told the title
pub(super) static STATUSES: AtomicU64 = AtomicU64::new(0);
pub(super) static SIGNALS: AtomicU64 = AtomicU64::new(0);
pub(super) static EVENTS: AtomicU64 = AtomicU64::new(0);
/// How often the title asked for a status, and got "not complete"
static ASKED: AtomicU64 = AtomicU64::new(0);
static ASKED_PENDING: AtomicU64 = AtomicU64::new(0);

const FIRST_LINE_MS: u64 = 10_000;
const NEXT_LINE_MS: u64 = 60_000;

pub(super) fn register(q: &Arc<QueueInner>) {
    let mut all = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    all.retain(|w| w.strong_count() != 0);
    all.push(Arc::downgrade(q));
}

pub(super) fn note_status_asked(complete: bool) {
    ASKED.fetch_add(1, Ordering::Relaxed);
    if !complete {
        ASKED_PENDING.fetch_add(1, Ordering::Relaxed);
    }
}

/// When the lines are due: `FIRST_LINE_MS` after the last request, then every `NEXT_LINE_MS`.
#[derive(Default)]
pub(super) struct Idle {
    requests: u64,
    since_ms: u64,
    next_ms: u64,
}

impl Idle {
    pub(super) fn due(&mut self, requests: u64, now_ms: u64) -> Option<u64> {
        if requests != self.requests || requests == 0 {
            *self = Idle { requests, since_ms: now_ms, next_ms: now_ms + FIRST_LINE_MS };
            return None;
        }
        if now_ms < self.next_ms {
            return None;
        }
        self.next_ms = now_ms + NEXT_LINE_MS;
        Some(now_ms - self.since_ms)
    }
}

/// Never waits: a lock that is held is itself the answer.
pub(super) fn queue_line(q: &QueueInner) -> String {
    let pending = match q.pending.try_lock() {
        Ok(p) => {
            let of = |f: fn(&Entry) -> bool| p.entries.iter().filter(|e| f(e)).count();
            format!(
                "{} not submitted ({} requests, {} statuses, {} signals), next request #{}",
                p.entries.len(),
                of(|e| matches!(e, Entry::Request { .. } | Entry::Refused { .. })),
                of(|e| matches!(e, Entry::Status(..))),
                of(|e| matches!(e, Entry::Signal(..))),
                p.next_seq
            )
        }
        Err(_) => "its entries are locked".into(),
    };
    let batches = match q.pooled.try_lock() {
        Ok(p) => format!("{} batches wait, scheduled {}, status so far {:#x}", p.batches.len(), p.scheduled, p.since_status),
        Err(_) => "its batches are locked".into(),
    };
    let running = q.worker_active.0.try_lock().map_or("locked".into(), |a| a.to_string());
    format!(
        "capacity {}, submits by itself {}, closed {}: {pending}; {batches}; worker busy {running}",
        q.capacity,
        q.auto_submit,
        q.closed.load(Ordering::Acquire)
    )
}

/// Call every activity turn.
pub(crate) fn log_idle_state() {
    static IDLE: Mutex<Idle> = Mutex::new(Idle { requests: 0, since_ms: 0, next_ms: 0 });
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LAST: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let Some(idle) = IDLE.lock().unwrap_or_else(|e| e.into_inner()).due(REQUESTS.load(Ordering::Relaxed), now) else {
        return;
    };
    let (asked, waiting) = (ASKED.load(Ordering::Relaxed), ASKED_PENDING.load(Ordering::Relaxed));
    let (asked_before, waiting_before) = (LAST[0].swap(asked, Ordering::Relaxed), LAST[1].swap(waiting, Ordering::Relaxed));
    crate::xlog_info!(
        "DirectStorage: nothing read for {} s; told so far: {} statuses, {} signals, {} events; statuses the title asked for since the last such line: {} ({} not complete)",
        idle / 1000,
        STATUSES.load(Ordering::Relaxed),
        SIGNALS.load(Ordering::Relaxed),
        EVENTS.load(Ordering::Relaxed),
        asked - asked_before,
        waiting - waiting_before
    );
    // (an `Arc` made here may be the last one: it must not go away under the list's lock)
    let queues: Vec<_> = QUEUES.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade).collect();
    for (i, q) in queues.iter().enumerate() {
        crate::xlog_info!("DirectStorage: queue {i}: {}", queue_line(q));
    }
}

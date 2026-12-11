//! The fences that queues (or the CPU) signal, and how far each has come: sampled by the history's
//! thread while the device is well, so that the report of a removal says which signal the GPU
//! reached last on every fence – UCL's own (sparse, tile and upload queues, progress) as the title's.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, TryLockError};
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;

/// Maximum number of fences retained for sampling.
pub(in super::super) const MOST: usize = 4096;

struct Seen {
    /// held, so that sampling never touches a freed fence
    fence: Arc<ID3D12Fence>,
    /// the queue of its last Signal (0: the CPU)
    queue: usize,
    /// the most recent signal value, and when it was recorded
    signalled: u64,
    at: f64,
    /// what the GPU had reached when last sampled, and since when
    done: u64,
    since: f64,
}

unsafe impl Send for Seen {}

#[derive(Default)]
struct Fences {
    map: HashMap<usize, Seen>,
    /// signals of fences not followed, the table being full
    dropped: u64,
    /// when the last sample was taken
    sampled: f64,
}

impl Fences {
    fn update_signal(&mut self, fence: usize, queue: usize, value: u64, now: f64) -> bool {
        if let Some(s) = self.map.get_mut(&fence) {
            s.queue = queue;
            s.signalled = value;
            s.at = now;
            true
        } else {
            false
        }
    }

    fn take_oldest_completed(&mut self) -> Option<(usize, Seen)> {
        let (&oldest, _) = self.map.iter().filter(|(_, s)| s.done >= s.signalled).min_by(|(_, a), (_, b)| a.at.total_cmp(&b.at))?;
        self.map.remove(&oldest).map(|s| (oldest, s))
    }
}

static FENCES: Mutex<Option<Fences>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Fences) -> R) -> R {
    let mut g = FENCES.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Fences::default))
}

#[cfg(test)]
pub(super) fn with_table_locked(f: impl FnOnce()) {
    let _guard = FENCES.lock().unwrap();
    f();
}

/// A Signal of `fence` to `value` on `queue` (0: on the CPU) at `now`, before the call.
pub(in super::super) fn note_signal(queue: usize, fence: *mut c_void, value: u64, now: f64) {
    let key = fence as usize;
    if fence.is_null() || with(|t| t.update_signal(key, queue, value, now)) {
        return;
    }
    let Some(f) = (unsafe { ID3D12Fence::from_raw_borrowed(&fence) }) else { return };
    // Both AddRef and the Release of a candidate that loses the insertion race run unlocked.
    let owned = Arc::new(f.clone());
    let evicted = with(|t| {
        if t.update_signal(key, queue, value, now) {
            return None;
        }
        let evicted = if t.map.len() == MOST {
            let Some(evicted) = t.take_oldest_completed() else {
                t.dropped += 1;
                return None;
            };
            Some(evicted)
        } else {
            None
        };
        t.map.insert(key, Seen { fence: owned.clone(), queue, signalled: value, at: now, done: 0, since: now });
        evicted
    });
    if let Some((evicted_key, evicted_seen)) = evicted {
        // Forget before dropping the held COM reference so a newly allocated fence at the same
        // address cannot inherit the old entry or race with removal.
        super::super::submit_markers::forget_fence(evicted_key);
        drop(evicted_seen);
    }
}

/// What every followed fence has reached, at `now`. A removed device answers u64::MAX: that is
/// not taken, so the values stay those of before the removal.
pub(in super::super) fn sample(now: f64) {
    // Sample the driver's value without triggering the title wrapper's readbacks or filtering.
    sample_with(now, |fence| unsafe { super::super::real::native_fence_completed(fence) });
}

pub(super) fn sample_with(now: f64, mut completed: impl FnMut(&ID3D12Fence) -> u64) {
    let mut snapshot: Vec<_> = with(|t| t.map.iter().map(|(&key, s)| (key, s.fence.clone(), 0)).collect());
    for (_, fence, value) in &mut snapshot {
        *value = completed(fence);
    }
    with(|t| {
        if now < t.sampled {
            return;
        }
        for (key, fence, v) in &snapshot {
            let Some(s) = t.map.get_mut(key) else { continue };
            if Arc::ptr_eq(&s.fence, fence) && *v != u64::MAX && *v != s.done {
                s.done = *v;
                s.since = now;
            }
        }
        t.sampled = now;
    });
}

/// The fences whose GPU has not reached their most recent signal, oldest change first; then a count of
/// those that had.
pub(super) fn text() -> String {
    text_with_retry(Duration::from_millis(100), || std::thread::sleep(Duration::from_millis(1)))
}

pub(super) fn text_with_retry(wait: Duration, mut pause: impl FnMut()) -> String {
    let until = Instant::now() + wait;
    let mut g = loop {
        match FENCES.try_lock() {
            Ok(g) => break g,
            Err(TryLockError::Poisoned(e)) => break e.into_inner(),
            Err(TryLockError::WouldBlock) if Instant::now() < until => pause(),
            Err(TryLockError::WouldBlock) => return "\nfences: the table was busy\n".into(),
        }
    };
    let Some(t) = g.as_mut() else { return "\nfences: none followed\n".into() };
    let mut behind: Vec<(&usize, &Seen)> = t.map.iter().filter(|(_, s)| s.done < s.signalled).collect();
    behind.sort_by(|a, b| a.1.since.total_cmp(&b.1.since));
    let mut s = format!(
        "\nfences, sampled last at {:.3} s: {} followed ({} signals of others not), {} not at their latest signal\n",
        t.sampled,
        t.map.len(),
        t.dropped,
        behind.len()
    );
    for (f, x) in behind {
        let on = if x.queue == 0 { "the CPU".to_string() } else { format!("queue {:#x}", x.queue) };
        _ = writeln!(s, "fence {f:#x}: reached {} (since {:.3} s), signalled to {} at {:.3} s on {on}", x.done, x.since, x.signalled, x.at);
    }
    s
}

/// Snapshot of the last sampled completed value for every followed fence (never touches the
/// device, safe to call during device-removal reporting).
pub(in super::super) fn completed_snapshot() -> HashMap<usize, u64> {
    let until = Instant::now() + Duration::from_millis(100);
    let g = loop {
        match FENCES.try_lock() {
            Ok(g) => break g,
            Err(TryLockError::Poisoned(e)) => break e.into_inner(),
            Err(TryLockError::WouldBlock) if Instant::now() < until => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(TryLockError::WouldBlock) => return HashMap::new(),
        }
    };
    let Some(t) = g.as_ref() else { return HashMap::new() };
    t.map.iter().map(|(&k, s)| (k, s.done)).collect()
}

/// Live completed value for one tracked fence (`fence_ptr`), combining the cached sampler value
/// with one `GetCompletedValue` call outside `FENCES` (ignoring `u64::MAX` on removal). Used only
/// on the resubmission path of `UCL_SUBMIT_MARKERS=1` so back-to-back submits between 50 ms
/// sampler ticks do not falsely look overlapped.
pub(in super::super) fn query_completed(fence_ptr: usize) -> Option<u64> {
    let (cached, fence) = {
        let g = FENCES.lock().unwrap_or_else(|e| e.into_inner());
        let s = g.as_ref()?.map.get(&fence_ptr)?;
        (s.done, Arc::clone(&s.fence))
    };
    let live = unsafe { super::super::real::native_fence_completed(&fence) };
    if live != u64::MAX {
        Some(cached.max(live))
    } else {
        Some(cached)
    }
}

#[cfg(test)]
pub(super) fn raw(f: &ID3D12Fence) -> *mut c_void {
    f.as_raw()
}

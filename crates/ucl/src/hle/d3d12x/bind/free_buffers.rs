//! Buffers taken back once their fence has passed: the wait for the oldest one, the pools of free ones, their ages.
use super::*;

pub(super) const FENCE_WAIT_LIMIT: std::time::Duration = std::time::Duration::from_millis(10);
const FENCE_WAIT_RESCAN_INTERVAL: std::time::Duration = std::time::Duration::from_millis(1);
pub(super) const FENCE_WAIT_YIELD_POLLS: u32 = 64;
pub(super) const FENCE_WAIT_SLEEP: std::time::Duration = std::time::Duration::from_micros(200);
const FENCE_WAIT_BACKOFF_MS: u64 = 250;
pub(super) static WAIT_BACKOFF_UNTIL_MS: AtomicU64 = AtomicU64::new(0);
/// Times `reclaim_fenced`, on any thread, put completed batches into `FREE_RES`.
static RECLAIMS: AtomicU64 = AtomicU64::new(0);

fn epoch_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

pub(super) fn active_wait_limit(limit: std::time::Duration) -> std::time::Duration {
    let until = WAIT_BACKOFF_UNTIL_MS.load(Ordering::Acquire);
    if until != 0 && epoch_ms() < until {
        std::time::Duration::ZERO
    } else {
        limit
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WaitStep {
    Progressed,
    Stopped,
}

/// Poll the oldest healthy submitted `FencedBatch` up to `deadline` when cap pressure prevents
/// allocation, skipping or stopping on removed-device batches. Reclaim completed batches
/// on other queues periodically during the wait and again when it ends. What another thread
/// reclaims meanwhile counts too: its buffers are free for this one to take.
pub(super) fn wait_oldest_fenced_until(deadline: std::time::Instant) -> WaitStep {
    #[cfg(not(test))]
    let now = std::time::Instant::now;
    #[cfg(test)]
    let now = tests::fence_wait_now;
    if FENCED_BYTES.load(Ordering::Acquire) == 0 || now() >= deadline {
        return WaitStep::Stopped;
    }
    let reclaims = RECLAIMS.load(Ordering::Acquire);
    let reclaimed = || reclaim_fenced() > 0 || RECLAIMS.load(Ordering::Acquire) != reclaims;
    let marks = {
        let fenced = FENCED_RES.lock().unwrap();
        let Some(oldest) = fenced.iter().find(|b| !b.marks.iter().any(|(f, v)| unsafe { fence_state(f, *v) == FenceState::Removed })) else {
            return WaitStep::Stopped;
        };
        oldest.marks.clone()
    };
    let mut next_reclaim = now() + FENCE_WAIT_RESCAN_INTERVAL;
    let mut polls = 0u32;
    let mut timed_out = false;
    'wait: for (fence, value) in &marks {
        loop {
            match unsafe { fence_state(fence, *value) } {
                FenceState::Completed => break,
                FenceState::Removed => return WaitStep::Stopped,
                FenceState::Pending => {
                    #[cfg(test)]
                    tests::signal_fence_on_wait(fence, polls);
                    if matches!(unsafe { fence_state(fence, *value) }, FenceState::Completed) {
                        break;
                    }
                    if matches!(unsafe { fence_state(fence, *value) }, FenceState::Removed) {
                        return WaitStep::Stopped;
                    }
                    let polled_at = now();
                    if polled_at >= deadline {
                        timed_out = true;
                        break 'wait;
                    }
                    if polled_at >= next_reclaim {
                        if reclaimed() {
                            note_two_pass(TP_WAITED);
                            return WaitStep::Progressed;
                        }
                        next_reclaim = now() + FENCE_WAIT_RESCAN_INTERVAL;
                    }
                    if polls < FENCE_WAIT_YIELD_POLLS {
                        std::thread::yield_now();
                    } else {
                        std::thread::sleep(FENCE_WAIT_SLEEP);
                    }
                    polls += 1;
                }
            }
        }
    }
    if reclaimed() {
        note_two_pass(TP_WAITED);
        return WaitStep::Progressed;
    }
    if timed_out {
        WAIT_BACKOFF_UNTIL_MS.store(epoch_ms().saturating_add(FENCE_WAIT_BACKOFF_MS), Ordering::Release);
        note_two_pass(TP_WAIT_TIMEOUTS);
        return WaitStep::Stopped;
    }
    WaitStep::Progressed
}

pub(super) unsafe fn acquire_two_pass_buf_with_cap(
    dev: &ID3D12Device,
    min: u64,
    preferred_max: u64,
    hard_max: u64,
    what: &str,
    cap: u64,
    wait_limit: std::time::Duration,
) -> Result<Option<TwoPassBuf>, String> {
    let dev_key = dev.as_raw() as usize;
    let try_acquire = || -> Result<Option<TwoPassBuf>, String> {
        if let Some(b) = take_free(dev_key, min, preferred_max) {
            return Ok(Some(b));
        }
        if let Some(b) = TwoPassBuf::try_make_with_cap(dev, min, what, cap)? {
            return Ok(Some(b));
        }
        if hard_max > preferred_max {
            if let Some(b) = take_free(dev_key, min, hard_max) {
                return Ok(Some(b));
            }
        }
        Ok(None)
    };
    if let Some(b) = try_acquire()? {
        return Ok(Some(b));
    }
    let effective_wait = active_wait_limit(wait_limit);
    if !effective_wait.is_zero() {
        let deadline = std::time::Instant::now() + effective_wait;
        while std::time::Instant::now() < deadline {
            if wait_oldest_fenced_until(deadline) == WaitStep::Stopped {
                break;
            }
            if let Some(b) = try_acquire()? {
                return Ok(Some(b));
            }
        }
    }
    Ok(None)
}

pub(super) unsafe fn acquire_res_buf_with_cap(
    dev: &ID3D12Device,
    need: u64,
    min_fit: u64,
    existing_cap: u64,
    cap: u64,
    wait_limit: std::time::Duration,
) -> Result<Option<TwoPassBuf>, String> {
    if let Some(b) = acquire_two_pass_buf_with_cap(dev, need, need.saturating_mul(2), u64::MAX, "two-pass res buffer", cap, wait_limit)? {
        return Ok(Some(b));
    }
    let floor = record_buffer_bytes(min_fit).min(need);
    let dev_key = dev.as_raw() as usize;
    let mut cand = need;
    while cand > floor {
        // Walk every half-step bucket (`record_buffer_bytes` alternates 2^k and 1.5 * 2^(k-1))
        // so shrinking from e.g. 64 MiB tries 48 MiB before 32 MiB and keeps more mesh groups.
        let next = if cand.is_power_of_two() {
            cand - (cand >> 2)
        } else {
            cand.next_power_of_two() >> 1
        }
        .max(floor);
        if next >= cand || (existing_cap >= floor && next <= existing_cap) {
            break;
        }
        cand = next;
        if let Some(b) = take_free(dev_key, cand, u64::MAX) {
            note_two_pass(TP_SHRUNK);
            return Ok(Some(b));
        }
        if let Some(b) = TwoPassBuf::try_make_with_cap(dev, cand, "two-pass res buffer", cap)? {
            note_two_pass(TP_SHRUNK);
            return Ok(Some(b));
        }
    }
    Ok(None)
}

#[cfg(test)]
pub(super) fn retire_recording_res(allocator: usize, bufs: Vec<TwoPassBuf>, marks: Vec<(usize, ID3D12Fence, u64)>, untracked: bool) {
    retire_recording_res_for(0, 0, allocator, bufs, marks, untracked);
}

pub(super) fn retire_recording_res_for(
    list: usize,
    serial: u64,
    allocator: usize,
    bufs: Vec<TwoPassBuf>,
    marks: Vec<(usize, ID3D12Fence, u64)>,
    untracked: bool,
) {
    if bufs.is_empty() {
        return;
    }
    let dred_ei = super::super::dred::dred_ei();
    if !untracked && !marks.is_empty() {
        let all_done = marks.iter().all(|(_, f, v)| unsafe { fence_state(f, *v) == FenceState::Completed });
        if all_done {
            if dred_ei {
                let in_flight = list != 0 && super::super::alloc_pool::in_flight(list);
                note_retired(&bufs, list, serial, "marks complete", 0, &marks, in_flight);
            }
            put_free_bufs_tagged(bufs, "retire: free pool idle/over cap");
            return;
        }
        if dred_ei {
            note_retired(&bufs, list, serial, "fenced", 0, &marks, false);
        }
        let marks: Vec<(ID3D12Fence, u64)> = marks.into_iter().map(|(_, f, v)| (f, v)).collect();
        let bytes: u64 = bufs.iter().map(|b| b.bytes).sum();
        let mut fenced = FENCED_RES.lock().unwrap();
        fenced.push_back(FencedBatch { marks, bytes, bufs });
        #[cfg(test)]
        tests::observe_fenced_batch_publication();
        FENCED_BYTES.fetch_add(bytes, Ordering::Release);
        return;
    }
    if dred_ei {
        let rule = if allocator != 0 { "allocator" } else { "no allocator" };
        note_retired(&bufs, list, serial, rule, allocator, &[], false);
    }
    hold_res_until_reset(allocator, bufs);
}

pub(super) fn reclaim_fenced() -> u64 {
    if FENCED_BYTES.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut reclaimed_bufs = Vec::new();
    let mut reclaimed = 0u64;
    let gone = {
        let mut fenced = FENCED_RES.lock().unwrap();
        let mut i = 0;
        while i < fenced.len() {
            let done = fenced[i].marks.iter().all(|(f, v)| unsafe { fence_state(f, *v) == FenceState::Completed });
            if done {
                let batch = fenced.remove(i).unwrap();
                reclaimed += batch.bytes;
                reclaimed_bufs.extend(batch.bufs);
            } else {
                i += 1;
            }
        }
        // (before the lock goes and the bytes are taken off: a thread that finds the batch gone
        // from here finds its buffers free)
        let gone = add_free_bufs(reclaimed_bufs);
        if reclaimed > 0 {
            RECLAIMS.fetch_add(1, Ordering::Release);
            FENCED_BYTES.fetch_sub(reclaimed, Ordering::Release);
            WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
        }
        gone
    };
    let_go_tagged(gone, "fenced reclaim: free pool idle/over cap");
    reclaimed
}

pub(super) fn effective_free_res_idle(hard_pressure: bool) -> std::time::Duration {
    if hard_pressure {
        super::super::vram::HARD_IDLE
    } else {
        FREE_RES_IDLE
    }
}

pub(in crate::hle::d3d12x) fn release_allocator_res(allocator: usize) {
    reclaim_fenced();
    let aged = UNKNOWN_RES.lock().unwrap().take_older(std::time::Instant::now(), UNKNOWN_RES_AGE);
    let bufs = ALLOC_RES.lock().unwrap().as_mut().and_then(|m| m.remove(&allocator));
    let bufs: Vec<_> = bufs.into_iter().flatten().chain(aged).collect();
    if bufs.is_empty() {
        let free_cap = two_pass_cap().min(FREE_RES_CAP);
        let gone = {
            let (mut free, idle) = free_res_with_policy(free_cap);
            let mut gone = free.take_idle(std::time::Instant::now(), idle);
            gone.extend(free.trim_to_cap());
            gone
        };
        let_go_tagged(gone, "allocator reset: idle");
    } else {
        put_free_bufs_tagged(bufs, "allocator reset: free pool idle/over cap");
    }
}

/// Immediately release GPU-completed fenced and idle two-pass scratch/record buffers under VRAM
/// pressure, dropping COM objects outside the pool mutex: they are gone when this returns, if the
/// queues are past a fence value signalled now within `DRAIN_WAIT`. (An adopted buffer waits for
/// that as well: some in the pool are only taken to be done, after `UNKNOWN_RES_AGE`.)
pub(in crate::hle::d3d12x) fn drain_free_res() -> u64 {
    let_free_res_go(|free| free.drain_all().0)
}

/// `drain_free_res` for the reclaim worker, which comes every few seconds while memory is short:
/// the few buffers that the next frames take again stay (`UCL_TWO_PASS_HARD_KEEP`).
pub(in crate::hle::d3d12x) fn trim_free_res() -> u64 {
    // (counters and settings read outside the lock, as in `free_res_with_policy`)
    let (presents, boundaries) = super::super::present::counters();
    let keep = hard_keep_now();
    let_free_res_go(|free| {
        free.presents = presents.max(boundaries);
        free.take_all_but(std::time::Instant::now(), keep, HARD_KEEP_BYTES)
    })
}

fn let_free_res_go(take: impl FnOnce(&mut FreePool<TwoPassBuf>) -> Vec<TwoPassBuf>) -> u64 {
    const DRAIN_WAIT: std::time::Duration = std::time::Duration::from_millis(100);
    reclaim_fenced();
    let gone = FREE_RES.try_lock().map_or(Vec::new(), |mut free| take(&mut free));
    let bytes: u64 = gone.iter().map(|b| b.bytes).sum();
    if super::super::dred::dred_ei() && !gone.is_empty() {
        let ids: Vec<u64> = gone.iter().map(|b| b.id).collect();
        crate::xlog_info!(
            "D3D12.X: DRED: two-pass VRAM drain let go {} buffers ({} MiB): #{ids:?}",
            gone.len(),
            bytes >> 20,
        );
    }
    let_go_tagged(gone, "VRAM drain");
    unsafe { super::super::late_release::flush_wait(DRAIN_WAIT) };
    bytes
}

/// A buffer of `FREE_RES` on the device `dev` of `min..=max` bytes, for a recording to take.
pub(super) fn take_free(dev: usize, min: u64, max: u64) -> Option<TwoPassBuf> {
    reclaim_fenced();
    let free_cap = two_pass_cap().min(FREE_RES_CAP);
    let (gone, picked) = {
        let (mut free, idle) = free_res_with_policy(free_cap);
        let mut gone = free.take_idle(std::time::Instant::now(), idle);
        let picked = free.take(dev, min, max);
        gone.extend(free.trim_to_cap());
        (gone, picked)
    };
    // (outside the lock)
    let_go_tagged(gone, "take_free: idle");
    if picked.is_some() {
        note_two_pass(TP_REUSED);
    }
    picked
}

/// How long the two-pass buffers of a recording with no known allocator are kept: no fence or
/// allocator says when the GPU is done with them (a list UCL never saw reset, a segment reset
/// onto none), so time does – far past any frame in flight.
pub(super) const UNKNOWN_RES_AGE: std::time::Duration = std::time::Duration::from_secs(10);
/// Most bytes of them kept; past it the oldest go early (logged).
pub(super) const UNKNOWN_RES_CAP: u64 = 1 << 30;

/// Things of `bytes` each kept from when they were handed over until they are old enough.
pub(super) struct Aging<T> {
    pub(super) held: std::collections::VecDeque<(std::time::Instant, u64, T)>,
    pub(super) bytes: u64,
    cap: u64,
}

impl<T> Aging<T> {
    pub(super) const fn new(cap: u64) -> Self {
        Aging { held: std::collections::VecDeque::new(), bytes: 0, cap }
    }

    /// Keep `items` (bytes, item) from `now`. Past the cap the oldest go (dropped here): how many.
    pub(super) fn hold(&mut self, now: std::time::Instant, items: Vec<(u64, T)>) -> usize {
        for (b, t) in items {
            self.bytes += b;
            self.held.push_back((now, b, t));
        }
        let mut over = 0;
        while self.bytes > self.cap && self.held.len() > 1 {
            let (_, b, _) = self.held.pop_front().unwrap();
            self.bytes -= b;
            over += 1;
        }
        over
    }

    /// What has been kept `age` or longer at `now`.
    pub(super) fn take_older(&mut self, now: std::time::Instant, age: std::time::Duration) -> Vec<T> {
        let mut out = Vec::new();
        while self.held.front().is_some_and(|&(at, _, _)| now.saturating_duration_since(at) >= age) {
            let (_, b, t) = self.held.pop_front().unwrap();
            self.bytes -= b;
            out.push(t);
        }
        out
    }
}

/// the two-pass buffers of recordings with no known allocator (`hold_res_until_reset`)
pub(super) static UNKNOWN_RES: Mutex<Aging<TwoPassBuf>> = Mutex::new(Aging::new(UNKNOWN_RES_CAP));

/// Buffers the GPU is done with, kept for the recordings that need one next (`FREE_RES`): each
/// with when it was handed back (and the presents then), its bytes and its device, oldest first.
/// What it keeps is what recordings took again in the last `FREE_RES_IDLE` and the last `keep`
/// presents, and at most `cap` bytes, so a steady frame takes back what the one before it handed
/// back and makes none.
pub(super) struct FreePool<T> {
    pub(super) free: Vec<((std::time::Instant, u64), u64, usize, T)>,
    pub(super) bytes: u64,
    pub(super) cap: u64,
    pub(super) presents: u64,
    pub(super) keep: u64,
    /// `keep` holds for the newest of them up to this many bytes
    pub(super) keep_bytes: u64,
}

impl<T> FreePool<T> {
    pub(super) const fn new(cap: u64) -> Self {
        FreePool { free: Vec::new(), bytes: 0, cap, presents: 0, keep: 0, keep_bytes: u64::MAX }
    }

    /// Evict the oldest kept items while `self.bytes > self.cap`.
    pub(super) fn trim_to_cap(&mut self) -> Vec<T> {
        let mut over = Vec::new();
        while self.bytes > self.cap && !self.free.is_empty() {
            let (_, b, _, t) = self.free.remove(0);
            self.bytes -= b;
            over.push(t);
        }
        over
    }

    /// Keep `item` of `bytes` on the device `dev` from `now`. Past the cap the oldest go (what
    /// is returned).
    pub(super) fn put(&mut self, now: std::time::Instant, bytes: u64, dev: usize, item: T) -> Vec<T> {
        self.bytes += bytes;
        self.free.push(((now, self.presents), bytes, dev, item));
        self.trim_to_cap()
    }

    /// The smallest kept on `dev` of `min..=max` bytes, of those the last handed back (so the
    /// ones no recording needs grow old and go).
    pub(super) fn take(&mut self, dev: usize, min: u64, max: u64) -> Option<T> {
        let i = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, &(_, b, d, _))| d == dev && b >= min && b <= max)
            .min_by_key(|&(i, &(_, b, _, _))| (b, std::cmp::Reverse(i)))?
            .0;
        let (_, b, _, t) = self.free.remove(i);
        self.bytes -= b;
        Some(t)
    }

    /// The oldest kept, of any size and device, until they come to `bytes`. None when all of
    /// them come to less: then all stay.
    pub(super) fn take_room(&mut self, bytes: u64) -> Option<Vec<T>> {
        if self.bytes < bytes {
            return None;
        }
        let mut freed = 0;
        let n = self
            .free
            .iter()
            .take_while(|&&(_, b, ..)| {
                let more = freed < bytes;
                freed += b;
                more
            })
            .count();
        Some(
            self.free
                .drain(..n)
                .map(|(_, b, _, t)| {
                    self.bytes -= b;
                    t
                })
                .collect(),
        )
    }

    /// What was kept `age` or longer at `now` and for `keep` presents (or `FREE_RES_LATEST`, or
    /// past `keep_bytes`), no recording having taken it.
    pub(super) fn take_idle(&mut self, now: std::time::Instant, age: std::time::Duration) -> Vec<T> {
        let mut left = self.bytes;
        let n = self
            .free
            .iter()
            .take_while(|&&((at, presents), b, ..)| {
                let idle = now.saturating_duration_since(at);
                let kept = self.presents.saturating_sub(presents) < self.keep && left <= self.keep_bytes;
                left -= b;
                idle >= age && (!kept || idle >= FREE_RES_LATEST)
            })
            .count();
        self.free
            .drain(..n)
            .map(|(_, b, _, t)| {
                self.bytes -= b;
                t
            })
            .collect()
    }

    /// Take all, of any age, but the newest `bytes` that came back in the last `keep` presents.
    pub(super) fn take_all_but(&mut self, now: std::time::Instant, keep: u64, bytes: u64) -> Vec<T> {
        let policy = (std::mem::replace(&mut self.keep, keep), std::mem::replace(&mut self.keep_bytes, bytes));
        let gone = self.take_idle(now, std::time::Duration::ZERO);
        (self.keep, self.keep_bytes) = policy;
        gone
    }

    /// Take every buffer currently kept in the pool (for OOM pressure recovery).
    pub(super) fn drain_all(&mut self) -> (Vec<T>, u64) {
        let bytes = std::mem::replace(&mut self.bytes, 0);
        let items = self.free.drain(..).map(|(_, _, _, t)| t).collect();
        (items, bytes)
    }
}

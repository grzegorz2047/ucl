//! A submit of shared two-pass records, and the records a draw writes into them.
use super::*;

/// Gate hook around native `ExecuteCommandLists` + completion marking inside `queue`'s submit
/// lease (`alloc_pool::SubmissionGate::submit` and `submit_receipted`).
///
/// Remaining risk: a title that either sends 256 two-pass lists to one queue or records lists with
/// the shared buffer before a second DIRECT queue exists, and then submits a pre-recorded shared
/// list on that second queue while the first queue is blocked longer than the bounded wait (2000 ms
/// per submit / 5000 ms process total) and a third party releases the first queue while the second
/// queue draws, can overlap both queues on the shared record buffer for those already-recorded
/// lists. The result is wrong geometry in those lists, and for the mesh-shader form a hang is not
/// ruled out because threads in one mesh group load output counts from the racing record
/// independently and can disagree on vertex/primitive bounds (`gpu/recomp/emit.rs`). A waiter also
/// executes without waiting while other concurrent waiters hold the rest of the process total
/// reserved, even if they refund part of it later. Sharing is turned off for the rest of the
/// process at the first foreign-queue sighting.
pub(in crate::hle::d3d12x) unsafe fn with_shared_two_pass_submit_opt(
    queue: *mut c_void,
    lists: &[*mut c_void],
    custom: Option<(std::time::Duration, &AtomicU64, &AtomicU64)>,
    run: impl FnOnce() -> Result<Option<(ID3D12Fence, u64)>, ()>,
) {
    let (wait_limit, total_budget_us, timeout_counter) = custom.unwrap_or((
        SHARED_WAIT_LIMIT_DEFAULT,
        &SHARED_WAIT_BUDGET_US,
        &SHARED_WAIT_TIMEOUTS,
    ));
    with_shared_two_pass_submit_inner(queue, lists, wait_limit, total_budget_us, timeout_counter, run);
}

unsafe fn with_shared_two_pass_submit_inner(
    queue: *mut c_void,
    lists: &[*mut c_void],
    wait_limit: std::time::Duration,
    total_budget_us: &AtomicU64,
    timeout_counter: &AtomicU64,
    run: impl FnOnce() -> Result<Option<(ID3D12Fence, u64)>, ()>,
) {
    if queue.is_null() || lists.is_empty() || TWO_PASS_LIST_COUNT.load(Ordering::Acquire) == 0 {
        let _ = run();
        return;
    }
    let tracked: Vec<*mut c_void> = {
        let g = TWO_PASS_LISTS.lock().unwrap();
        let Some(set) = g.as_ref() else {
            drop(g);
            let _ = run();
            return;
        };
        lists.iter().copied().filter(|&l| set.contains(&(l as usize))).collect()
    };
    if tracked.is_empty() {
        let _ = run();
        return;
    }
    let mut shared: Option<Arc<Shared>> = None;
    let mut shared_lists = 0u64;
    for l in tracked {
        if let Some(sh) = with(l, |s| s.shared.clone()) {
            shared_lists += 1;
            if shared.is_none() {
                shared = Some(sh);
            }
        }
    }
    let Some(shared) = shared else {
        let _ = run();
        return;
    };

    let q = queue as usize;
    let mut budget_lease: Option<SharedWaitBudgetLease<'_>> = None;
    let mut timed_out = false;
    let mut marks = shared.marks.lock().unwrap();

    loop {
        let has_unknown = marks.iter().any(|(_, m)| matches!(m, SharedMark::Unknown));
        let dev_removed = has_unknown && shared_device_removed(&shared);
        marks.retain(|(_, m)| match m {
            SharedMark::Done(fence, val) => fence_state(fence, *val) == FenceState::Pending,
            SharedMark::Unknown => {
                if dev_removed {
                    dec_shared_unknown_count();
                    false
                } else {
                    true
                }
            }
        });

        let mut foreign_fences: Vec<(ID3D12Fence, u64)> = Vec::new();
        let mut foreign_unknown = false;
        let mut first_foreign_q: Option<usize> = None;
        for (mq, m) in marks.iter() {
            if *mq == q {
                continue;
            }
            if first_foreign_q.is_none() {
                first_foreign_q = Some(*mq);
            }
            match m {
                SharedMark::Done(f, v) => foreign_fences.push((f.clone(), *v)),
                SharedMark::Unknown => foreign_unknown = true,
            }
        }
        if foreign_fences.is_empty() && !foreign_unknown {
            break;
        }

        shared.off.store(true, Ordering::Release);
        if let Some(fq) = first_foreign_q {
            if !shared.off_logged.swap(true, Ordering::AcqRel) {
                log_shared_disabled_second_queue(fq, q);
            }
        }

        let lease = match budget_lease.as_mut() {
            Some(lease) => lease,
            None => {
                let want_us = wait_limit.as_micros().min(u64::MAX as u128) as u64;
                let Some(lease) = SharedWaitBudgetLease::reserve(total_budget_us, want_us) else {
                    timed_out = true;
                    break;
                };
                budget_lease.insert(lease)
            }
        };
        if lease.remaining.is_zero() {
            timed_out = true;
            break;
        }
        let poll_rem = lease.remaining;
        let gen = shared.marks_gen.load(Ordering::Acquire);
        #[cfg(test)]
        SHARED_WAIT_POLLS_FOR_TEST.fetch_add(1, Ordering::Release);
        drop(marks);

        let _pc = super::super::pso_async::pc_call();
        let poll_start = std::time::Instant::now();
        let deadline = poll_start + poll_rem;
        if !foreign_fences.is_empty() {
            let _ = super::super::alloc_pool::poll_fences_until(&foreign_fences, deadline);
        }
        if foreign_unknown && std::time::Instant::now() < deadline {
            let mut polls = 0u32;
            while std::time::Instant::now() < deadline {
                if shared.marks_gen.load(Ordering::Acquire) != gen || shared_device_removed(&shared) {
                    break;
                }
                if polls < 64 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                polls += 1;
            }
        }
        let polled = poll_start.elapsed();
        super::super::gpu_watchdog::own_wait(polled);
        if let Some(lease) = budget_lease.as_mut() {
            lease.record_poll(polled);
        }
        drop(_pc);

        marks = shared.marks.lock().unwrap();
    }

    let waited = budget_lease.take().map_or(std::time::Duration::ZERO, SharedWaitBudgetLease::finish);

    if timed_out {
        let total = timeout_counter.fetch_add(shared_lists, Ordering::Relaxed) + shared_lists;
        crate::xlog_warn!(
            "D3D12.X: shared two-pass record buffer wait timed out on q{} (type {}) after {:.1} ms ({shared_lists} list(s), {total} total) – executing as recorded",
            super::super::list_x::queue_id(q),
            super::super::list_x::queue_type_str(q),
            waited.as_secs_f64() * 1e3,
        );
    }

    match run() {
        Ok(Some((fence, val))) => {
            record_shared_mark(&mut marks, q, SharedMark::Done(fence, val));
            shared.marks_gen.fetch_add(1, Ordering::Release);
        }
        Ok(None) | Err(()) => {
            shared.off.store(true, Ordering::Release);
            record_shared_mark(&mut marks, q, SharedMark::Unknown);
            shared.marks_gen.fetch_add(1, Ordering::Release);
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::xlog_warn!(
                    "D3D12.X: shared two-pass submission mark failed on q{} (type {}); disabling shared buffer and treating queue work as pending until a later mark succeeds",
                    super::super::list_x::queue_id(q),
                    super::super::list_x::queue_type_str(q),
                );
            }
        }
    }
    drop(marks);
}

/// Choose the record buffer for a two-pass draw: the device-shared 32 MiB buffer when eligible
/// and enabled, otherwise a per-list record buffer (`records_for`).
pub(super) unsafe fn records_for_draw(
    this: *mut c_void,
    need: u64,
    record_bytes: u64,
    can_slice: bool,
    batch: bool,
) -> Result<(ID3D12Resource, u64, u64, Records), String> {
    if let Some(shared) = shared_records_for(this, need, record_bytes, can_slice, batch) {
        return Ok(shared);
    }
    records_for(this, need, record_bytes, batch)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn records_for_draw_with(
    this: *mut c_void,
    need: u64,
    record_bytes: u64,
    can_slice: bool,
    batch: bool,
    shared_enabled: bool,
    budget_cap: u64,
    share_after: u32,
) -> Result<(ID3D12Resource, u64, u64, Records), String> {
    if let Some(shared) = shared_records_for_with(
        this,
        need,
        record_bytes,
        can_slice,
        batch,
        shared_enabled,
        || budget_cap,
        share_after,
        || super::super::real::list_device(this),
    ) {
        return Ok(shared);
    }
    records_for_with_caps(this, need, record_bytes, batch, record_cap(budget_cap), budget_cap)
}

unsafe fn shared_records_for(
    this: *mut c_void,
    need: u64,
    record_bytes: u64,
    can_slice: bool,
    batch: bool,
) -> Option<(ID3D12Resource, u64, u64, Records)> {
    let defer = two_pass_defer();
    let alloc_bytes = if defer {
        batch_records_bytes().max(INDIRECT_RECORDS)
    } else {
        INDIRECT_RECORDS
    };
    let effective_batch = batch && !defer;
    shared_records_for_sized(
        this,
        need,
        record_bytes,
        can_slice,
        effective_batch,
        alloc_bytes,
        two_pass_shared(),
        two_pass_cap,
        share_after_for(direct_queues_seen()),
        || super::super::real::list_device(this),
    )
}

/// Acquire the device-shared two-pass record buffer for deferred `UCL_TWO_PASS_BATCH=2` runs on
/// a single direct queue (guarded by `with_shared_two_pass_submit_opt`). Leaves `batch_open = true`
/// and `record_open = Some(WHOLE)` on attach so the first run emits `UAV(Some(shared))` before
/// compute passes. Never allocates a second buffer or grows; callers flush when full.
pub(super) unsafe fn shared_batch_records_for(
    this: *mut c_void,
    min_bytes: u64,
) -> Option<Arc<Shared>> {
    shared_batch_records_for_with(
        this,
        min_bytes,
        two_pass_shared(),
        two_pass_cap,
        share_after_for(direct_queues_seen()),
        || super::super::real::list_device(this),
    )
}

pub(super) unsafe fn shared_batch_records_for_with(
    this: *mut c_void,
    min_bytes: u64,
    shared_enabled: bool,
    budget_cap: impl FnOnce() -> u64,
    share_after: u32,
    device_of: impl FnOnce() -> Option<ID3D12Device>,
) -> Option<Arc<Shared>> {
    if !shared_enabled {
        return None;
    }
    let alloc_bytes = min_bytes.max(INDIRECT_RECORDS);
    let sh = acquire_shared_buf(
        this,
        alloc_bytes,
        budget_cap,
        share_after,
        device_of,
    )?;
    (sh.buf.bytes >= min_bytes).then_some(sh)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn shared_records_for_with(
    this: *mut c_void,
    need: u64,
    record_bytes: u64,
    can_slice: bool,
    batch: bool,
    shared_enabled: bool,
    budget_cap: impl FnOnce() -> u64,
    share_after: u32,
    device_of: impl FnOnce() -> Option<ID3D12Device>,
) -> Option<(ID3D12Resource, u64, u64, Records)> {
    shared_records_for_sized(
        this,
        need,
        record_bytes,
        can_slice,
        batch,
        INDIRECT_RECORDS,
        shared_enabled,
        budget_cap,
        share_after,
        device_of,
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn shared_records_for_sized(
    this: *mut c_void,
    need: u64,
    record_bytes: u64,
    can_slice: bool,
    batch: bool,
    alloc_bytes: u64,
    shared_enabled: bool,
    budget_cap: impl FnOnce() -> u64,
    share_after: u32,
    device_of: impl FnOnce() -> Option<ID3D12Device>,
) -> Option<(ID3D12Resource, u64, u64, Records)> {
    if batch || !shared_enabled || !can_share_two_pass_records(need, record_bytes, can_slice) {
        return None;
    }
    let sh = acquire_shared_buf(this, alloc_bytes, budget_cap, share_after, device_of)?;
    Some((sh.buf.res.clone(), sh.va, sh.buf.bytes, Records::Whole))
}

unsafe fn acquire_shared_buf(
    this: *mut c_void,
    alloc_bytes: u64,
    budget_cap: impl FnOnce() -> u64,
    share_after: u32,
    device_of: impl FnOnce() -> Option<ID3D12Device>,
) -> Option<Arc<Shared>> {
    // Fast path: a recording that already took the shared buffer keeps it even if `off` is set;
    // a recording whose slow check already refused skips repeated device/SHARED lookups until reset or split.
    let (existing_shared, refused) = with(this, |s| (s.shared.clone(), s.shared_refused));
    if let Some(sh) = existing_shared {
        return Some(sh);
    }
    if refused {
        return None;
    }
    let refuse = || {
        with(this, |s| s.shared_refused = true);
        None
    };
    // Slow path: first eligible draw of this recording.
    if super::super::list_x::tracked_list_type(this) != Some(D3D12_COMMAND_LIST_TYPE_DIRECT)
        || !super::super::alloc_pool::enabled()
    {
        return refuse();
    }
    let Some(dev) = device_of() else {
        return refuse();
    };
    let dev_key = dev.as_raw() as usize;
    let mut created_log: Option<(u32, u32, u32)> = None;
    let sh = {
        let mut g = SHARED.lock().unwrap();
        let map = g.get_or_insert_with(HashMap::new);
        let entry = if share_after == 0 {
            map.entry(dev_key).or_default()
        } else {
            match map.get_mut(&dev_key) {
                Some(entry) => entry,
                None => {
                    drop(g);
                    return refuse();
                }
            }
        };
        if entry.off || entry.seen < share_after {
            drop(g);
            return refuse();
        }
        match &entry.buf {
            Some(SharedBufSlot::Ready(existing)) => {
                if existing.off.load(Ordering::Acquire) {
                    entry.off = true;
                    drop(g);
                    return refuse();
                }
                Arc::clone(existing)
            }
            Some(SharedBufSlot::RetryAfter(until)) if std::time::Instant::now() < *until => {
                drop(g);
                return None;
            }
            _ => match TwoPassBuf::try_make_with_cap(&dev, alloc_bytes, "shared two-pass record buffer", record_cap(budget_cap())) {
                Ok(Some(buf)) => {
                    let va = buf.res.GetGPUVirtualAddress();
                    let made = Arc::new(Shared {
                        buf,
                        va,
                        off: AtomicBool::new(false),
                        off_logged: AtomicBool::new(false),
                        marks_gen: AtomicU64::new(0),
                        marks: Mutex::new(Vec::new()),
                    });
                    entry.buf = Some(SharedBufSlot::Ready(Arc::clone(&made)));
                    created_log = Some((share_after, entry.seen, direct_queues_seen()));
                    made
                }
                Ok(None) => {
                    entry.buf = Some(SharedBufSlot::RetryAfter(std::time::Instant::now() + SHARED_RETRY_BACKOFF));
                    drop(g);
                    return None;
                }
                Err(e) => {
                    static WARNED: AtomicBool = AtomicBool::new(false);
                    if !WARNED.swap(true, Ordering::Relaxed) {
                        crate::xlog_warn!("D3D12.X: shared two-pass record buffer creation failed (falling back to per-list buffers): {e}");
                    }
                    entry.buf = Some(SharedBufSlot::RetryAfter(std::time::Instant::now() + SHARED_RETRY_BACKOFF));
                    drop(g);
                    return None;
                }
            },
        }
    };
    let cap = sh.buf.bytes;
    if let Some((after, seen, direct_queues)) = created_log {
        if after == 0 {
            crate::xlog_info!(
                "D3D12.X: shared two-pass record buffer ({} MiB) enabled from the start ({direct_queues} direct queue(s) seen)",
                cap >> 20,
            );
        } else {
            crate::xlog_info!(
                "D3D12.X: shared two-pass record buffer ({} MiB) enabled after {seen} two-pass list(s) on one queue (threshold {after}, {direct_queues} direct queue(s) seen)",
                cap >> 20,
            );
        }
    }
    with(this, |s| {
        if s.shared.is_none() {
            s.shared = Some(Arc::clone(&sh));
            s.record_open = Some(WHOLE);
            s.batch_open = true;
        }
    });
    track_two_pass_list(this as usize);
    Some(sh)
}

/// Remove a test device's shared record-buffer state once its GPU work is idle.
#[cfg(test)]
pub(super) unsafe fn remove_shared_device_for_test(dev: usize) {
    let removed = SHARED.lock().unwrap().as_mut().and_then(|m| m.remove(&dev));
    if let Some(entry) = removed {
        if let Some(SharedBufSlot::Ready(sh)) = entry.buf {
            let unknowns = sh
                .marks
                .lock()
                .unwrap()
                .iter()
                .filter(|(_, m)| matches!(m, SharedMark::Unknown))
                .count();
            for _ in 0..unknowns {
                dec_shared_unknown_count();
            }
        }
    }
}

/// Clear the per-queue first-two-pass log latch when a queue address is retired.
pub(in crate::hle::d3d12x) fn forget_two_pass_queue_log(queue: usize) {
    if let Some(seen) = TWO_PASS_QUEUES_LOGGED.lock().unwrap().as_mut() {
        seen.remove(&queue);
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn make_and_let_go_two_pass_for_test(
    dev: &ID3D12Device,
    bytes: u64,
    before_let_go: impl FnOnce(),
) -> Result<(), String> {
    let b = TwoPassBuf::try_make_with_cap(dev, bytes, "test two-pass buf", u64::MAX)?
        .ok_or_else(|| "cap refused".to_string())?;
    before_let_go();
    let_go(vec![b]);
    Ok(())
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn lock_warp_tests_for_test() -> std::sync::MutexGuard<'static, ()> {
    tests::lock_warp_tests()
}

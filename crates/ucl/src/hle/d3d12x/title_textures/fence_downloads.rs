//! Downloads tied to a fence: written into the title's memory once the fence has passed.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DownloadWrite { pub(super) subresource: u32, state: D3D12_RESOURCE_STATES, writer: GpuWriter }

pub(in crate::hle::d3d12x) struct ReadyDownload { pub(super) res: usize, pub(super) generation: u64, pub(super) target: usize, pub(super) format: u32, pub(super) writes: Vec<DownloadWrite>, pub(super) ticket: PendingDownload, pub(super) since: u64 }

struct FenceDownloads { fence: ID3D12Fence, value: u64, downloads: Vec<Option<ReadyDownload>> }

#[derive(Default)]
pub(super) struct FenceDownloadState {
    batches: Vec<FenceDownloads>,
    /// A detached fence is being published outside this mutex. Its mirrored completion must
    /// remain hidden until the owner restores any work which could not be published.
    processing: BTreeSet<usize>,
    /// Ties which have claimed a fence but have not installed their batch yet. Native polling,
    /// event arming, and reservation bookkeeping stay outside this mutex during that interval.
    tying: BTreeMap<usize, usize>,
}

impl FenceDownloadState {
    /// Register an installer. True means this is the first pending work for this fence and must
    /// ensure that a safe baseline exists. Production fences are AddRef-retained for the process
    /// lifetime, so their raw addresses cannot be reused while this state matters.
    pub(super) fn begin_tie(&mut self, fence: usize) -> bool {
        let initialize_safe = !self.processing.contains(&fence)
            && !self.tying.contains_key(&fence)
            && !self.batches.iter().any(|batch| batch.fence.as_raw() as usize == fence);
        *self.tying.entry(fence).or_insert(0) += 1;
        initialize_safe
    }

    pub(super) fn finish_tie(&mut self, fence: usize) {
        let count = self.tying.get_mut(&fence).expect("finishing an unregistered texture download tie");
        *count -= 1;
        if *count == 0 { self.tying.remove(&fence); }
    }

    fn tie_in_progress(&self, fence: usize) -> bool {
        self.tying.contains_key(&fence)
    }

    pub(super) fn begin_processing(&mut self, fence: usize) -> bool {
        !self.tie_in_progress(fence) && self.processing.insert(fence)
    }

    pub(super) fn any_pending(&self) -> bool {
        !self.batches.is_empty() || !self.processing.is_empty() || !self.tying.is_empty()
    }
}

static FENCE_DOWNLOADS: Mutex<FenceDownloadState> = Mutex::new(FenceDownloadState {
    batches: Vec::new(),
    processing: BTreeSet::new(),
    tying: BTreeMap::new(),
});
static FENCE_DOWNLOADS_CV: std::sync::Condvar = std::sync::Condvar::new();
static DOWNLOADS_PENDING: AtomicBool = AtomicBool::new(false);
static SCHEDULED_DOWNLOADS_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SAFE_VALUE_EPOCH: AtomicU64 = AtomicU64::new(1);
static FENCE_WAIT_SHUTDOWN: AtomicBool = AtomicBool::new(false);
static FENCE_WAIT_SHUTDOWN_EVENT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static FENCE_WAIT_INTERCEPTED: AtomicU64 = AtomicU64::new(0);
/// Post-wait audit counter: increments only if a non-device-removed release wakes the title while
/// `safe_fence_value < target`. External title-side early-wake proof still comes from Lab fixtures.
static FENCE_WAIT_UNALIGNED_RELEASES: AtomicU64 = AtomicU64::new(0);
static FENCE_WAIT_WITHHELD_EVENTS: AtomicU64 = AtomicU64::new(0);
static FENCE_WAIT_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
static FENCE_WAIT_DEVICE_REMOVED: AtomicU64 = AtomicU64::new(0);
static FENCE_WAIT_WORKER_STOPPED: AtomicU64 = AtomicU64::new(0);
static FENCE_WAIT_CANCELLED: AtomicU64 = AtomicU64::new(0);
static FENCE_WAIT_WRAPPER_FALLBACKS: AtomicU64 = AtomicU64::new(0);
/// Deferred-source download counters: resolved to materialized backing vs unmaterialized/dropped.
static DOWNLOAD_DEFERRED_RESOLVED: AtomicU64 = AtomicU64::new(0);
static DOWNLOAD_DEFERRED_NOT_MAT: AtomicU64 = AtomicU64::new(0);

/// `(resolved, not_materialized)` counts for fence downloads whose source was a deferred texture.
pub(in crate::hle::d3d12x) fn download_deferred_stats() -> (u64, u64) {
    (
        DOWNLOAD_DEFERRED_RESOLVED.load(Ordering::Relaxed),
        DOWNLOAD_DEFERRED_NOT_MAT.load(Ordering::Relaxed),
    )
}

/// Whether `res` currently has an in-flight download reservation in `SCHEDULED_DOWNLOADS`.
/// Safe to call while holding `TEXTURES.lock()` (matches `submit_prepared_downloads` lock order:
/// `TEXTURES` -> `SCHEDULED_DOWNLOADS`).
pub(super) fn has_scheduled_download(res: usize) -> bool {
    if !DOWNLOADS_PENDING.load(Ordering::Acquire)
        && SCHEDULED_DOWNLOADS_COUNT.load(Ordering::Acquire) == 0
    {
        return false;
    }
    SCHEDULED_DOWNLOADS
        .lock()
        .unwrap()
        .iter()
        .any(|&(r, ..)| r == res)
}

/// Terminal outcome of waiting for `safe_fence_value(fence, native)` to reach `target`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum FenceVisibilityWait {
    /// Visible watermark reached `>= target`.
    Ready { visible: u64 },
    /// Device removal observed (`GetDeviceRemovedReason` failed or native returned `u64::MAX`).
    DeviceRemoved { visible: u64 },
    /// The background `ucl-fences` download worker died or failed to spawn while waiting.
    WorkerStopped { visible: u64 },
    /// Process shutdown (`end_title`) cancelled the wait.
    Cancelled { visible: u64 },
    /// Bounded wait slice expired with device and worker alive while `visible < target`.
    TimedOut { visible: u64 },
}

impl FenceVisibilityWait {
    /// Visibility watermark captured at the wait decision point.
    pub(in crate::hle::d3d12x) fn visible(self) -> u64 {
        match self {
            Self::Ready { visible }
            | Self::DeviceRemoved { visible }
            | Self::WorkerStopped { visible }
            | Self::Cancelled { visible }
            | Self::TimedOut { visible } => visible,
        }
    }
}

/// Wake any threads waiting on `FENCE_DOWNLOADS_CV` (e.g., on worker exit).
pub(in crate::hle::d3d12x) fn notify_fence_waiters() {
    FENCE_DOWNLOADS_CV.notify_all();
}

/// Whether `end_title` has initiated fence-wait shutdown.
pub(in crate::hle::d3d12x) fn fence_wait_shutting_down() -> bool {
    FENCE_WAIT_SHUTDOWN.load(Ordering::Acquire)
}

/// Process-lifetime manual-reset Win32 event signaled by [`begin_fence_wait_shutdown`] so fallback
/// waiter threads can wake immediately via `WaitForMultipleObjects` without polling.
pub(in crate::hle::d3d12x) fn fence_wait_shutdown_event() -> *mut c_void {
    let existing = FENCE_WAIT_SHUTDOWN_EVENT.load(Ordering::Acquire);
    if existing != 0 {
        return existing as *mut c_void;
    }
    let initial = i32::from(FENCE_WAIT_SHUTDOWN.load(Ordering::Acquire));
    let h = unsafe {
        windows_sys::Win32::System::Threading::CreateEventW(
            std::ptr::null(),
            1, // manual-reset
            initial,
            std::ptr::null(),
        )
    };
    if h.is_null() {
        return std::ptr::null_mut();
    }
    match FENCE_WAIT_SHUTDOWN_EVENT.compare_exchange(
        0,
        h as usize,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => {
            if FENCE_WAIT_SHUTDOWN.load(Ordering::Acquire) {
                unsafe {
                    windows_sys::Win32::System::Threading::SetEvent(h);
                }
            }
            h
        }
        Err(winner) => {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(h);
            }
            winner as *mut c_void
        }
    }
}

/// Cancel pending fence visibility waits cleanly during `end_title`.
pub(in crate::hle::d3d12x) fn begin_fence_wait_shutdown() {
    FENCE_WAIT_SHUTDOWN.store(true, Ordering::Release);
    let h = FENCE_WAIT_SHUTDOWN_EVENT.load(Ordering::Acquire);
    if h != 0 {
        unsafe {
            windows_sys::Win32::System::Threading::SetEvent(h as *mut c_void);
        }
    }
    FENCE_DOWNLOADS_CV.notify_all();
}

/// Audit a post-wait release point (title event signal or blocking wait `S_OK` return). Increments
/// `FENCE_WAIT_UNALIGNED_RELEASES` and logs an error if a non-device-removed wake occurred with
/// `visible < target`. Returns `true` iff an unaligned release was detected.
pub(in crate::hle::d3d12x) fn audit_fence_wait_release(
    fence: usize,
    target: u64,
    visible: u64,
    device_removed: bool,
    woke_title: bool,
) -> bool {
    if woke_title && !device_removed && visible < target {
        FENCE_WAIT_UNALIGNED_RELEASES.fetch_add(1, Ordering::Relaxed);
        crate::xlog_error!(
            "D3D12.X: fence wait released title with visible={visible} < target={target} (fence={fence:#x})"
        );
        return true;
    }
    false
}

/// Record that a title fence event was withheld after abnormal visibility wait termination.
pub(in crate::hle::d3d12x) fn note_fence_wait_withheld_event() {
    FENCE_WAIT_WITHHELD_EVENTS.fetch_add(1, Ordering::Relaxed);
}

/// Record a fallback path when `RegisterWaitForSingleObject` / `CreateEventW` failed.
pub(in crate::hle::d3d12x) fn note_fence_wait_wrapper_fallback() {
    FENCE_WAIT_WRAPPER_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}
pub(super) static SCHEDULED_DOWNLOADS: Mutex<BTreeSet<(usize, u64, u64, u32, u64)>> = Mutex::new(BTreeSet::new());
pub(super) static SAFE_FENCE_VALUES: Mutex<BTreeMap<usize, u64>> = Mutex::new(BTreeMap::new());

thread_local! {
    /// Per-thread 8-entry cache of `(epoch, fence, max_noted)` for lock-free repeat fence polls
    /// while `DOWNLOADS_PENDING == false`. Invalidated globally whenever a download ties.
    static TLS_SAFE_FENCES: std::cell::RefCell<(u64, [(usize, u64); 8], usize)> = const {
        std::cell::RefCell::new((0, [(0, 0); 8], 0))
    };
}

pub(super) fn ensure_safe_baseline(values: &mut BTreeMap<usize, u64>, fence: usize) {
    values.entry(fence).or_insert(0);
}

pub(super) fn note_safe_value(values: &mut BTreeMap<usize, u64>, fence: usize, value: u64) {
    values.entry(fence).and_modify(|safe| *safe = (*safe).max(value)).or_insert(value);
}

fn writer_at(entry: &Entry, subresource: usize) -> Option<GpuWriter> {
    match entry.gpu_writers.as_slice() {
        [] => None, [writer] => *writer, writers => writers.get(subresource).copied().flatten(),
    }
}

pub(super) fn download_writes(res: usize, entry: &Entry, queue: WriterQueueId) -> Vec<DownloadWrite> {
    // (asked for every texture at every signal of a title's queue, and nearly none was written by
    // the GPU)
    if entry.gpu_writers.is_empty() {
        return Vec::new();
    }
    let n = subresource_count(&entry.tex);
    let scheduled = SCHEDULED_DOWNLOADS.lock().unwrap();
    (0..n).filter_map(|subresource| {
        let writer = writer_at(entry, subresource)?;
        (writer.queue == queue && !scheduled.contains(&(res, entry.generation, writer.queue.generation, subresource as u32, writer.epoch)))
            .then(|| DownloadWrite { subresource: subresource as u32, state: if entry.states.len() == n { entry.states[subresource] } else { entry.states[0] }, writer })
    }).collect()
}

struct DownloadSnapshot { res: usize, generation: u64, target: usize, format: u32, tex: Arc<xg::Texture>, device: ID3D12Device, source: ID3D12Resource, writes: Vec<DownloadWrite>, plan: Option<TextureDownloadPlan> }

pub(in crate::hle::d3d12x) struct PreparedDownloads { id: WriterQueueId, snapshots: Vec<DownloadSnapshot> }
#[cfg(test)]
impl PreparedDownloads {
    pub(super) fn snapshot_len(&self) -> usize {
        self.snapshots.len()
    }
}

#[derive(Debug)]
pub(in crate::hle::d3d12x) enum SubmitDownloadsError { Stale, Failed(String) }

pub(super) fn download_current(entry: &Entry, generation: u64, target: usize, writes: &[DownloadWrite]) -> bool {
    entry.generation == generation && entry.src == target && writes.iter().all(|w| writer_at(entry, w.subresource as usize) == Some(w.writer))
}

/// Build readback lists outside the queue turn. The state is validated again at insertion.
/// Writes owned by another queue are left for a signal on that exact queue.
pub(in crate::hle::d3d12x) unsafe fn prepare_downloads(queue: *mut c_void) -> PreparedDownloads {
    let id = super::super::list_x::queue_identity(queue as usize).unwrap_or(WriterQueueId { raw: queue as usize, generation: 0 });
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return PreparedDownloads { id, snapshots: Vec::new() } };
    let queue_type = q.GetDesc().Type;
    if !download_queue_type_supported(queue_type) { return PreparedDownloads { id, snapshots: Vec::new() } }
    let candidates: Vec<DownloadSnapshot> = {
        let table = TEXTURES.lock().unwrap();
        table.by_res.iter().filter_map(|(&res, entry)| {
            let writes = download_writes(res, entry, id);
            if writes.is_empty() { return None }
            let source = ID3D12Resource::from_raw_borrowed(&(res as *mut c_void))?.clone();
            let device = ID3D12Device::from_raw_borrowed(&(entry.device as *mut c_void))?.clone();
            // Do NOT call `source.GetDesc()` while holding `TEXTURES`: `res_get_desc` acquires
            // `DEFERRED` (lock order forbids nesting `DEFERRED` inside `TEXTURES`).
            Some(DownloadSnapshot { res, generation: entry.generation, target: entry.src, format: 0,
                tex: Arc::clone(&entry.tex), device, source, writes, plan: None })
        }).collect()
    };
    let mut snapshots = Vec::new();
    let mut unmaterialized_writes: Vec<(usize, u64, Vec<DownloadWrite>)> = Vec::new();
    for mut snapshot in candidates {
        if super::super::vram::is_deferred(snapshot.res) {
            let Some(real_src) = super::super::vram::materialized_resource(snapshot.res) else {
                let state = super::super::vram::deferred_state_name(snapshot.res);
                DOWNLOAD_DEFERRED_NOT_MAT.fetch_add(1, Ordering::Relaxed);
                static LOG_NOT_MAT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOG_NOT_MAT.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_warn!(
                        "D3D12.X: fence download skipped unmaterialized deferred source {:#x} (va={:#x}, state={state}, writes={}); dropping stale gpu_writers",
                        snapshot.res,
                        snapshot.target,
                        snapshot.writes.len(),
                    );
                }
                unmaterialized_writes.push((snapshot.res, snapshot.generation, snapshot.writes));
                continue;
            };
            DOWNLOAD_DEFERRED_RESOLVED.fetch_add(1, Ordering::Relaxed);
            snapshot.source = real_src;
        }
        snapshot.format = snapshot.source.GetDesc().Format.0 as u32;
        let selected: Vec<_> = snapshot.writes.iter().map(|w| (w.subresource, w.state)).collect();
        let Ok(plan) = prepare_texture_download(&snapshot.device, &snapshot.source, queue_type, Arc::clone(&snapshot.tex), snapshot.format, &selected) else { continue };
        snapshot.plan = Some(plan);
        snapshots.push(snapshot);
    }
    if !unmaterialized_writes.is_empty() {
        // With no materialized backing resource there are no GPU bytes to read back; clearing the
        // exact matching writers prevents spinning on every subsequent Signal.
        let mut table = TEXTURES.lock().unwrap();
        for (res, generation, writes) in unmaterialized_writes {
            let Some(entry) = table.by_res.get_mut(&res) else { continue };
            if entry.generation != generation {
                continue;
            }
            let n = subresource_count(&entry.tex);
            if entry.gpu_writers.is_empty() {
                continue;
            }
            if entry.gpu_writers.len() != n {
                entry.gpu_writers = vec![entry.gpu_writers.first().copied().flatten(); n];
            }
            for w in writes {
                if let Some(slot) = entry.gpu_writers.get_mut(w.subresource as usize) {
                    if *slot == Some(w.writer) {
                        *slot = None;
                    }
                }
            }
            if entry.gpu_writers.iter().all(Option::is_none) {
                entry.gpu_writers.clear();
                from_memory_again(entry);
            }
        }
    }
    PreparedDownloads { id, snapshots }
}

/// Validate and insert prepared lists while the caller owns `queue`'s turn. A stale snapshot
/// submits nothing, so the caller can rebuild outside the turn and retry.
pub(in crate::hle::d3d12x) unsafe fn submit_prepared_downloads(queue: *mut c_void, prepared: PreparedDownloads) -> Result<Vec<ReadyDownload>, SubmitDownloadsError> {
    if prepared.snapshots.is_empty() { return Ok(Vec::new()) }
    if super::super::list_x::queue_identity(queue as usize) != Some(prepared.id) { return Err(SubmitDownloadsError::Stale) }
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return Ok(Vec::new()) };
    let table = TEXTURES.lock().unwrap();
    let mut scheduled = SCHEDULED_DOWNLOADS.lock().unwrap();
    let valid = prepared.snapshots.iter().all(|snapshot| {
        table.by_res.get(&snapshot.res).is_some_and(|entry| {
            entry.generation == snapshot.generation
                && entry.src == snapshot.target
                && snapshot.writes.iter().all(|w| {
                    !scheduled.contains(&(snapshot.res, snapshot.generation, w.writer.queue.generation, w.subresource, w.writer.epoch))
                        &&
                    writer_at(entry, w.subresource as usize) == Some(w.writer)
                        && (if entry.states.len() == subresource_count(&entry.tex) {
                            entry.states[w.subresource as usize]
                        } else {
                            entry.states[0]
                        }) == w.state
                })
        })
    });
    if !valid { return Err(SubmitDownloadsError::Stale) }
    let keys: Vec<_> = prepared.snapshots.iter().flat_map(|snapshot| snapshot.writes.iter().map(|write| {
        (snapshot.res, snapshot.generation, write.writer.queue.generation, write.subresource, write.writer.epoch)
    })).collect();
    for &key in &keys { scheduled.insert(key); }
    SCHEDULED_DOWNLOADS_COUNT.store(scheduled.len(), Ordering::Release);
    drop(scheduled);
    drop(table);
    let mut ready = Vec::new();
    for snapshot in prepared.snapshots {
        let submitted = match snapshot.plan.unwrap().submit(q) {
            Ok(submitted) => submitted,
            Err(error) => { rollback_reservations(&keys); return Err(SubmitDownloadsError::Failed(error)) }
        };
        if let Some(error) = submitted.signal_error { rollback_reservations(&keys); return Err(SubmitDownloadsError::Failed(format!("texture download completion signal failed: {error}"))) }
        ready.push(ReadyDownload { res: snapshot.res, generation: snapshot.generation, target: snapshot.target, format: snapshot.format, writes: snapshot.writes, ticket: submitted.ticket, since: crate::hle::kernelx::memory_changes::now() });
    }
    Ok(ready)
}

pub(super) fn rollback_reservations(keys: &[(usize, u64, u64, u32, u64)]) {
    let mut scheduled = SCHEDULED_DOWNLOADS.lock().unwrap();
    for key in keys { scheduled.remove(key); }
    SCHEDULED_DOWNLOADS_COUNT.store(scheduled.len(), Ordering::Release);
}

/// Tie already-submitted readbacks to the title fence queued immediately after them.
pub(in crate::hle::d3d12x) unsafe fn tie_downloads(fence: *mut c_void, value: u64, downloads: Vec<ReadyDownload>) {
    if downloads.is_empty() { return }
    let Some(fence) = ID3D12Fence::from_raw_borrowed(&fence).cloned() else { return };
    let key = fence.as_raw() as usize;
    let pre_completed = super::super::real::native_fence_completed(&fence);
    {
        SAFE_VALUE_EPOCH.fetch_add(1, Ordering::AcqRel);
        let mut state = FENCE_DOWNLOADS.lock().unwrap();
        if state.begin_tie(key) {
            let mut safe = SAFE_FENCE_VALUES.lock().unwrap();
            if pre_completed != u64::MAX {
                note_safe_value(&mut safe, key, pre_completed.min(value.saturating_sub(1)));
            } else {
                ensure_safe_baseline(&mut safe, key);
            }
        }
        DOWNLOADS_PENDING.store(true, Ordering::Release);
    }
    let event = super::super::fence_x::wake_event();
    for download in &downloads { download.ticket.arm(event); }
    {
        let mut scheduled = SCHEDULED_DOWNLOADS.lock().unwrap();
        for download in &downloads { for write in &download.writes {
            scheduled.insert((download.res, download.generation, write.writer.queue.generation, write.subresource, write.writer.epoch));
        } }
        SCHEDULED_DOWNLOADS_COUNT.store(scheduled.len(), Ordering::Release);
    }
    {
        let mut state = FENCE_DOWNLOADS.lock().unwrap();
        state.batches.push(FenceDownloads { fence: fence.clone(), value, downloads: downloads.into_iter().map(Some).collect() });
        state.finish_tie(key);
        DOWNLOADS_PENDING.store(true, Ordering::Release);
        FENCE_DOWNLOADS_CV.notify_all();
    }
    let _ = fence.SetEventOnCompletion(value, event);
}

fn pt40_scratch(n: usize) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    if buf.try_reserve_exact(n).is_err() {
        static MISSED: AtomicU64 = AtomicU64::new(0);
        let count = MISSED.fetch_add(1, Ordering::Relaxed) + 1;
        if count.is_power_of_two() {
            crate::alloc_guard::say(format_args!("ucl: PS5 PT40 held_download={count} bytes={n}\n"));
        }
        return Err("download scratch unavailable".into());
    }
    buf.resize(n, 0);
    Ok(buf)
}

#[test]
fn pt40_failed_scratch_is_retryable() {
    assert!(pt40_scratch(usize::MAX).is_err());
    let buf = pt40_scratch(8_921_088).unwrap();
    assert_eq!(buf.len(), 8_921_088);
    assert_eq!(buf[buf.len() - 1], 0);
}

fn publish_download(download: &ReadyDownload) -> Result<bool, String> {
    if !download.ticket.is_complete() { return Ok(false); }
    {
        let table = TEXTURES.lock().unwrap();
        let Some(entry) = table.by_res.get(&download.res) else { return Ok(true) };
        if !download_current(entry, download.generation, download.target, &download.writes) { return Ok(true); }
    }
    let size = usize::try_from(download.ticket.layout().size()).map_err(|_| "texture download destination is too large")?;
    let at = download.target;
    if size == 0 || at == 0 || at.checked_add(size).is_none() { return Ok(false); }
    // For a permanent coherent mapping, snapshot once and keep only changed
    // offsets before writing. Do not retain a shared slice across the write.
    let coherent = crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(at, size));
    let mut console = pt40_scratch(size)?;
    let mut current = Vec::new();
    let mut before = Vec::new();
    if coherent {
        if !unsafe { crate::hle::dstorage::read_own(at, console.as_mut_ptr(), size) } {
            unsafe { read_committed_into(at, &mut console); }
        }
        before = pt40_page_hashes(at, &console)?;
    } else {
        current = match unsafe { super::super::uma_driver::read_vram_bytes(at, size) } {
            Some(data) => data,
            None => {
                let mut bytes = pt40_scratch(size)?;
                unsafe { read_committed_into(at, &mut bytes); }
                bytes
            }
        };
        console.copy_from_slice(&current);
    }
    let decoded = unsafe { download.ticket.with_completed_bytes(|readback| {
        for (write, footprint) in download.writes.iter().zip(download.ticket.footprints()) {
            reverse_layout_subresource(download.ticket.layout(), download.format, write.subresource, footprint.footprint, readback, &mut console)
                .map_err(|e| format!("cannot reverse texture download layout: {e:?}"))?;
        }
        Ok(())
    })? };
    if decoded.is_none() { return Ok(false); }
    let spans = if coherent { Some(pt40_changed(at, &before, &console)?) } else { None };
    let mut table = TEXTURES.lock().unwrap();
    let Some(entry) = table.by_res.get_mut(&download.res) else { return Ok(true) };
    if !download_current(entry, download.generation, download.target, &download.writes) { return Ok(true) }
    if super::super::readback_check::enabled() {
        super::super::readback_check::download(download.since, at, size);
    }
    if let Some(runs) = spans {
        unsafe { pt40_publish_runs(at, &console, runs); }
    } else if !unsafe { write_changed_pages(at, &current, &console) } { return Ok(false); }
    let n = subresource_count(&entry.tex);
    if entry.gpu_writers.len() != n {
        entry.gpu_writers = vec![entry.gpu_writers.first().copied().flatten(); n];
    }
    for write in &download.writes {
        let slot = &mut entry.gpu_writers[write.subresource as usize];
        if *slot == Some(write.writer) { *slot = None; }
    }
    if entry.gpu_writers.iter().all(Option::is_none) {
        entry.gpu_writers.clear();
        from_memory_again(entry);
    }
    Ok(true)
}

/// Coalesce contiguous changed 4 KiB page slices in `old`/`new` anchored at `at`,
/// returning `(start_offset, end_offset)` runs within `0..new.len()`.
pub(super) fn changed_page_runs(at: usize, old: &[u8], new: &[u8]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut offset = 0;
    while offset < new.len() {
        let page_rem = 4096 - (at.wrapping_add(offset) & 4095);
        let end = offset.saturating_add(page_rem).min(new.len());
        if old[offset..end] != new[offset..end] {
            if let Some(last) = runs.last_mut() {
                if last.1 == offset {
                    last.1 = end;
                    offset = end;
                    continue;
                }
            }
            runs.push((offset, end));
        }
        offset = end;
    }
    runs
}

// Compare two generations of the private snapshot only. A title thread
// touching some unrelated page between snapshot and decode must not turn
// that page into a GPU dirty page. Preserve the address-aligned edge pages.
fn pt40_hash(page: &[u8]) -> u64 {
    use std::hash::Hasher;
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    hash.write(page);
    hash.finish()
}

fn pt40_page_hashes(at: usize, bytes: &[u8]) -> Result<Vec<u64>, String> {
    let mut result = Vec::new();
    result.try_reserve_exact(bytes.len().div_ceil(4096) + 1).map_err(|_| "no download page hashes")?;
    let mut pos = 0;
    while pos < bytes.len() {
        let end = (pos + 4096 - ((at + pos) & 4095)).min(bytes.len());
        result.push(pt40_hash(&bytes[pos..end]));
        pos = end;
    }
    Ok(result)
}

fn pt40_changed(at: usize, before: &[u64], after: &[u8]) -> Result<Vec<(usize, usize)>, String> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    runs.try_reserve_exact(before.len().div_ceil(2)).map_err(|_| "no download page runs")?;
    let mut pos = 0;
    for &old in before {
        if pos >= after.len() { return Err("invalid snapshot length".into()); }
        let end = (pos + 4096 - ((at + pos) & 4095)).min(after.len());
        if pt40_hash(&after[pos..end]) != old {
            if let Some(last) = runs.last_mut().filter(|last| last.1 == pos) {
                last.1 = end;
            } else {
                runs.push((pos, end));
            }
        }
        pos = end;
    }
    if pos != after.len() { return Err("short download snapshot".into()); }
    Ok(runs)
}

unsafe fn pt40_publish_runs(at: usize, new: &[u8], runs: Vec<(usize, usize)>) {
    let mut written_bytes = 0u64;
    for (offset, run_end) in runs {
        let len = run_end - offset;
        std::ptr::copy_nonoverlapping(new[offset..run_end].as_ptr(), (at + offset) as *mut u8, len);
        // Notify aliased textures immediately so coherence never waits on a future write-watch pass.
        gpu_wrote(at + offset, len);
        written_bytes = written_bytes.saturating_add(len as u64);
    }
    note_coherent_download_write(written_bytes);
}

#[test]
fn pt40_download_keeps_unwritten_pages_and_padding() {
    let mut original = vec![3; 12288];
    let mut updated = original.clone();
    let before = pt40_page_hashes(0x1000, &updated).unwrap();
    original[5000] = 42; // live CPU store between t0 and t2
    updated[12] = 9;
    updated[10000] = 7;
    let runs = pt40_changed(0x1000, &before, &updated).unwrap();
    assert_ne!(runs, changed_page_runs(0x1000, &original, &updated));
    assert_eq!(runs, [(0, 4096), (8192, 12288)]);
    let unaligned = pt40_page_hashes(4095, &[0; 4099]).unwrap();
    assert_eq!(pt40_changed(4095, &unaligned, &[1; 4099]).unwrap(), [(0, 4099)]);
    assert!(pt40_changed(4095, &unaligned[..1], &[1; 4099]).is_err());
    for (a, b) in runs { original[a..b].copy_from_slice(&updated[a..b]); }
    assert_eq!((original[12], original[5000], original[10000]), (9, 42, 7));
}

/// Write changed 4 KiB pages without faulting if the title concurrently unmaps one. Every
/// changed page must be committed and writable; otherwise its fence remains hidden and retries.
/// Contiguous changed pages within a VM region are coalesced into one `WriteProcessMemory` call
/// so publishing large GPU-written textures does not pay a per-4 KiB syscall and instruction-cache
/// flush while holding `TEXTURES`.
pub(super) unsafe fn write_changed_pages(at: usize, old: &[u8], new: &[u8]) -> bool {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD};
    if old.len() != new.len() || (!new.is_empty() && (at == 0 || at.checked_add(new.len()).is_none())) {
        return false;
    }
    if crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(at, new.len())) {
        pt40_publish_runs(at, new, changed_page_runs(at, old, new));
        return true;
    }
    for (mut offset, run_end) in changed_page_runs(at, old, new) {
        let Some(run_addr) = at.checked_add(offset) else { return false };
        // (a page committed on first use: its bytes change, so it is committed now)
        crate::hle::kernelx::lazy::ensure_sparse(run_addr, run_end - offset);
        let mut region_end = 0usize;
        while offset < run_end {
            let Some(address) = at.checked_add(offset) else { return false };
            if address >= region_end {
                let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                if VirtualQuery(address as *const c_void, &mut info, std::mem::size_of_val(&info)) == 0
                    || info.State != MEM_COMMIT
                    || info.Protect & 0xCC == 0
                    || info.Protect & PAGE_GUARD != 0
                {
                    return false;
                }
                region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
                if region_end <= address {
                    return false;
                }
            }
            let chunk_end = run_end.min(region_end.saturating_sub(at));
            let slice = &new[offset..chunk_end];
            if crate::util::under_wine() {
                std::ptr::copy_nonoverlapping(slice.as_ptr(), address as *mut u8, slice.len());
            } else if !crate::util::write_current_process_checked(address, slice) {
                return false;
            }
            // Announce completed chunks immediately so aliases see them even if a later chunk fails.
            gpu_wrote(address, slice.len());
            offset = chunk_end;
        }
    }
    true
}

fn unschedule(download: &ReadyDownload) {
    unschedule_writes(download.res, download.generation, &download.writes);
}

pub(super) fn unschedule_writes(res: usize, generation: u64, writes: &[DownloadWrite]) {
    let mut scheduled = SCHEDULED_DOWNLOADS.lock().unwrap();
    for write in writes { scheduled.remove(&(res, generation, write.writer.queue.generation, write.subresource, write.writer.epoch)); }
    SCHEDULED_DOWNLOADS_COUNT.store(scheduled.len(), Ordering::Release);
}

pub(super) fn batch_ready(blocked: &mut bool, target: u64, completed: u64) -> bool {
    if *blocked || target > completed { *blocked = true; false } else { true }
}

pub(super) fn take_matching<T>(values: &mut Vec<T>, mut matches: impl FnMut(&T) -> bool) -> Vec<T> {
    let mut taken = Vec::new();
    let mut kept = Vec::with_capacity(values.len());
    for value in values.drain(..) {
        if matches(&value) { taken.push(value) } else { kept.push(value) }
    }
    *values = kept;
    taken
}

/// Put detached older work before work tied to the same fence while it was being processed.
pub(super) fn restore_before_matching<T>(values: &mut Vec<T>, mut older: Vec<T>, matches: impl FnMut(&T) -> bool) {
    older.extend(take_matching(values, matches));
    values.extend(older);
}

pub(super) fn matching_through<T>(values: &[T], completed: u64, mut target: impl FnMut(&T) -> Option<u64>) -> bool {
    values.iter().any(|value| target(value).is_some_and(|target| target <= completed))
}

/// Apply every completed download through `value`. False withholds the title's mirrored fence
/// value until a transiently unavailable readback or destination can be retried. The GPU objects of
/// a finished download are not freed here, before the value is out (a free can stand in the driver
/// for long): `late_release` has them. Only the reference to the title's texture goes here: once the
/// value is out, the title's last Release of it is to be the last one.
pub(in crate::hle::d3d12x) fn complete_fence_downloads(fence: usize, value: u64) -> bool {
    if !DOWNLOADS_PENDING.load(Ordering::Acquire) { return true }
    let mut batches = {
        let mut state = FENCE_DOWNLOADS.lock().unwrap();
        if !state.begin_processing(fence) {
            return false;
        }
        let batches = take_matching(&mut state.batches, |batch| batch.fence.as_raw() as usize == fence);
        if batches.is_empty() {
            state.processing.remove(&fence);
            note_safe_value(&mut SAFE_FENCE_VALUES.lock().unwrap(), fence, value);
            FENCE_DOWNLOADS_CV.notify_all();
            return true;
        }
        batches
    };
    let mut ok = true;
    let mut blocked = false;
    let mut done = Vec::new();
    for batch in &mut batches {
        if !batch_ready(&mut blocked, batch.value, value) { ok &= batch.value > value; continue }
        for download in &mut batch.downloads {
            let Some(ready) = download.as_ref() else { continue };
            match publish_download(ready) {
                Ok(true) => {
                    unschedule(ready);
                    let mut ready = download.take().unwrap();
                    // (if the title released the texture meanwhile, this is its last reference, and
                    // `late_release::hold` leaves that to its thread at once: a texture is not pinned)
                    drop(ready.ticket.objects.as_mut().and_then(|o| o.source.take()));
                    done.push(ready);
                }
                Ok(false) => {
                    ok = false;
                    blocked = true;
                }
                Err(error) => {
                    crate::xlog_warn!("D3D12.X: {error}; holding title fence {fence:#x} at {value:#x}");
                    ok = false;
                    blocked = true;
                }
            }
        }
        blocked |= batch.downloads.iter().any(Option::is_some);
    }
    batches.retain(|batch| batch.downloads.iter().any(Option::is_some));
    {
        let mut state = FENCE_DOWNLOADS.lock().unwrap();
        // A tie which arrived while this fence was detached was not in `batches`. If the caller's
        // completed value already covers it, this pass cannot expose that value until another pass
        // publishes the arrival. Check while holding the same lock which accepts new ties.
        ok &= !matching_through(&state.batches, value, |batch| {
            (batch.fence.as_raw() as usize == fence).then_some(batch.value)
        });
        let tying = state.tie_in_progress(fence);
        ok &= !tying;
        restore_before_matching(&mut state.batches, batches, |batch| batch.fence.as_raw() as usize == fence);
        state.processing.remove(&fence);
        if ok {
            note_safe_value(&mut SAFE_FENCE_VALUES.lock().unwrap(), fence, value);
        } else if !tying {
            // Earlier batches on this fence may have published cleanly while a higher pipelined
            // batch (`m > target`) is still in flight: advance the visible watermark only up to
            // `min(value, min_pending - 1)` where zero unpublished downloads remain.
            if let Some(min_pending) = state
                .batches
                .iter()
                .filter(|b| b.fence.as_raw() as usize == fence)
                .map(|b| b.value)
                .min()
            {
                if min_pending > 0 {
                    note_safe_value(&mut SAFE_FENCE_VALUES.lock().unwrap(), fence, value.min(min_pending - 1));
                }
            }
        }
        DOWNLOADS_PENDING.store(state.any_pending(), Ordering::Release);
        FENCE_DOWNLOADS_CV.notify_all();
    }
    for download in done {
        super::super::late_release::let_go("a finished download's buffer and list", download);
    }
    ok
}

pub(in crate::hle::d3d12x) fn safe_fence_value(fence: usize, native: u64) -> u64 {
    if !DOWNLOADS_PENDING.load(Ordering::Acquire) {
        let epoch = SAFE_VALUE_EPOCH.load(Ordering::Acquire);
        let already_noted = TLS_SAFE_FENCES.with(|cell| {
            let Ok(mut c) = cell.try_borrow_mut() else { return false };
            if c.0 != epoch {
                c.0 = epoch;
                c.1 = [(0, 0); 8];
                c.2 = 0;
                return false;
            }
            c.1.iter().any(|&(f, v)| f == fence && native <= v)
        });
        if !already_noted {
            note_safe_value(&mut SAFE_FENCE_VALUES.lock().unwrap(), fence, native);
            TLS_SAFE_FENCES.with(|cell| {
                if let Ok(mut c) = cell.try_borrow_mut() {
                    if c.0 == epoch {
                        if let Some(slot) = c.1.iter_mut().find(|slot| slot.0 == fence) {
                            slot.1 = slot.1.max(native);
                        } else {
                            let idx = c.2 % c.1.len();
                            c.1[idx] = (fence, native);
                            c.2 = idx + 1;
                        }
                    }
                }
            });
        }
        return native;
    }
    if native != u64::MAX && complete_fence_downloads(fence, native) {
        native
    } else {
        SAFE_FENCE_VALUES.lock().unwrap().get(&fence).copied().unwrap_or(0)
    }
}

/// Internal testable single-slice core for [`wait_safe_fence_value`].
/// Every exit flows through a single post-lock visibility/removal/liveness/timeout decision so
/// an expired slice while `processing`/`tying` is always counted once and never silently skipped.
#[allow(clippy::too_many_arguments)]
fn wait_safe_fence_value_once_with(
    key: usize,
    target: u64,
    timeout: std::time::Duration,
    counted_intercept: &mut bool,
    native_completed: &mut impl FnMut() -> u64,
    device_removed: &mut impl FnMut() -> bool,
    worker_stopped: &mut impl FnMut() -> bool,
    cancelled: &mut impl FnMut() -> bool,
) -> FenceVisibilityWait {
    let mut native = native_completed();
    if device_removed() || (native == u64::MAX && !cancelled()) {
        FENCE_WAIT_DEVICE_REMOVED.fetch_add(1, Ordering::Relaxed);
        return FenceVisibilityWait::DeviceRemoved { visible: u64::MAX };
    }
    let vis = safe_fence_value(key, native);
    if vis >= target {
        return FenceVisibilityWait::Ready { visible: vis };
    }
    if native >= target && !*counted_intercept {
        *counted_intercept = true;
        FENCE_WAIT_INTERCEPTED.fetch_add(1, Ordering::Relaxed);
    }
    let deadline = std::time::Instant::now() + timeout;
    loop {
        if device_removed() || cancelled() || worker_stopped() {
            break;
        }
        let rem = deadline.saturating_duration_since(std::time::Instant::now());
        if rem.is_zero() {
            break;
        }
        let waited_cv = {
            let state = FENCE_DOWNLOADS.lock().unwrap_or_else(|e| e.into_inner());
            if state.processing.contains(&key) || state.tie_in_progress(key) {
                let _ = FENCE_DOWNLOADS_CV
                    .wait_timeout(state, rem.min(std::time::Duration::from_millis(2)));
                true
            } else {
                false
            }
        };
        if !waited_cv {
            let rem_after = deadline.saturating_duration_since(std::time::Instant::now());
            if !rem_after.is_zero() {
                std::thread::sleep(rem_after.min(std::time::Duration::from_micros(250)));
            }
        }
        native = native_completed();
        if device_removed() || (native == u64::MAX && !cancelled()) {
            break;
        }
        let vis = safe_fence_value(key, native);
        if vis >= target {
            return FenceVisibilityWait::Ready { visible: vis };
        }
        if native >= target && !*counted_intercept {
            *counted_intercept = true;
            FENCE_WAIT_INTERCEPTED.fetch_add(1, Ordering::Relaxed);
        }
    }
    // Single terminal decision outside all locks after rechecking visibility.
    let native = native_completed();
    if device_removed() || (native == u64::MAX && !cancelled()) {
        FENCE_WAIT_DEVICE_REMOVED.fetch_add(1, Ordering::Relaxed);
        return FenceVisibilityWait::DeviceRemoved { visible: u64::MAX };
    }
    let vis = safe_fence_value(key, native);
    if vis >= target {
        return FenceVisibilityWait::Ready { visible: vis };
    }
    if cancelled() {
        FENCE_WAIT_CANCELLED.fetch_add(1, Ordering::Relaxed);
        return FenceVisibilityWait::Cancelled { visible: vis };
    }
    if worker_stopped() {
        FENCE_WAIT_WORKER_STOPPED.fetch_add(1, Ordering::Relaxed);
        crate::xlog_error!(
            "D3D12.X: fence completion wait aborted because ucl-fences worker stopped (fence={key:#x}, target={target}, native={native}, visible={vis})"
        );
        return FenceVisibilityWait::WorkerStopped { visible: vis };
    }
    FENCE_WAIT_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
    FenceVisibilityWait::TimedOut { visible: vis }
}

/// Wait in bounded `slice` increments until `safe_fence_value` reaches `target`, the device is
/// removed, the `ucl-fences` worker stops, or shutdown cancels the wait. Never wakes the title
/// early while device and worker remain alive (`max_slices == None` in production).
#[allow(clippy::too_many_arguments)]
fn wait_safe_fence_value_slices_with_hook(
    key: usize,
    target: u64,
    slice: std::time::Duration,
    max_slices: Option<usize>,
    mut native_completed: impl FnMut() -> u64,
    mut device_removed: impl FnMut() -> bool,
    mut worker_stopped: impl FnMut() -> bool,
    mut cancelled: impl FnMut() -> bool,
    mut on_slice_timeout: impl FnMut(usize),
) -> FenceVisibilityWait {
    let mut counted_intercept = false;
    let mut warned = false;
    let mut slices = 0usize;
    loop {
        let outcome = wait_safe_fence_value_once_with(
            key,
            target,
            slice,
            &mut counted_intercept,
            &mut native_completed,
            &mut device_removed,
            &mut worker_stopped,
            &mut cancelled,
        );
        match outcome {
            FenceVisibilityWait::TimedOut { visible } => {
                slices += 1;
                if !warned {
                    warned = true;
                    crate::xlog_warn!(
                        "D3D12.X: fence completion wait exceeded {:?} slice while device/worker alive; continuing to wait (fence={key:#x}, target={target}, visible={visible})",
                        slice,
                    );
                }
                on_slice_timeout(slices);
                if max_slices.is_some_and(|limit| slices >= limit) {
                    return FenceVisibilityWait::TimedOut { visible };
                }
            }
            terminal => return terminal,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn wait_safe_fence_value_slices_with(
    key: usize,
    target: u64,
    slice: std::time::Duration,
    max_slices: Option<usize>,
    native_completed: impl FnMut() -> u64,
    device_removed: impl FnMut() -> bool,
    worker_stopped: impl FnMut() -> bool,
    cancelled: impl FnMut() -> bool,
) -> FenceVisibilityWait {
    wait_safe_fence_value_slices_with_hook(
        key,
        target,
        slice,
        max_slices,
        native_completed,
        device_removed,
        worker_stopped,
        cancelled,
        |_| {},
    )
}

/// Block in bounded `slice` increments until `fence`'s visible `safe_fence_value` reaches at least
/// `target`, aligning `SetEventOnCompletion` event delivery and blocking waits with
/// `GetCompletedValue` visibility. Never advances `SAFE_FENCE_VALUES` by fiat and never falls
/// through to an early title wake while the device and worker are alive.
pub(in crate::hle::d3d12x) unsafe fn wait_safe_fence_value(
    fence: &ID3D12Fence,
    target: u64,
    slice: std::time::Duration,
) -> FenceVisibilityWait {
    let key = fence.as_raw() as usize;
    wait_safe_fence_value_slices_with(
        key,
        target,
        slice,
        None,
        || super::super::real::fence_completed(fence),
        || super::super::real::device_is_removed_nonstopping(),
        super::super::fence_x::worker_stopped,
        || FENCE_WAIT_SHUTDOWN.load(Ordering::Acquire),
    )
}

fn fence_wait_telemetry_snapshot() -> [u64; 8] {
    [
        FENCE_WAIT_INTERCEPTED.load(Ordering::Relaxed),
        FENCE_WAIT_UNALIGNED_RELEASES.load(Ordering::Relaxed),
        FENCE_WAIT_WITHHELD_EVENTS.load(Ordering::Relaxed),
        FENCE_WAIT_TIMEOUTS.load(Ordering::Relaxed),
        FENCE_WAIT_DEVICE_REMOVED.load(Ordering::Relaxed),
        FENCE_WAIT_WORKER_STOPPED.load(Ordering::Relaxed),
        FENCE_WAIT_CANCELLED.load(Ordering::Relaxed),
        FENCE_WAIT_WRAPPER_FALLBACKS.load(Ordering::Relaxed),
    ]
}

fn format_fence_wait_telemetry(c: [u64; 8]) -> String {
    format!(
        "D3D12.X: fence wait visibility summary: intercepted={}, unaligned_releases={}, withheld_events={}, timeouts={}, device_removed={}, worker_stopped={}, cancelled={}, wrapper_fallbacks={}",
        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]
    )
}

fn should_emit_periodic_fence_telemetry(last: &mut Option<[u64; 8]>, now: [u64; 8]) -> bool {
    if *last == Some(now) {
        false
    } else {
        *last = Some(now);
        true
    }
}

/// Log how many native fence completions arrived ahead of `safe_fence_value` (intercepted and
/// held), any post-wait unaligned releases caught by UCL's own release audit, withheld title
/// events, slice timeouts, removals, worker stops, shutdown cancellations, and wrapper fallbacks.
/// Lock-free (reads only atomics), safe to call on normal exit, `ExitProcess`, and `end_title`.
pub(crate) fn log_fence_wait_telemetry() {
    crate::xlog_info!("{}", format_fence_wait_telemetry(fence_wait_telemetry_snapshot()));
}

/// Periodic sampler called every 10 s: emits an initial zero baseline on the first tick even if
/// all counters are 0, and re-emits whenever any counter changes.
pub(crate) fn log_fence_wait_telemetry_periodic() {
    static LAST: Mutex<Option<[u64; 8]>> = Mutex::new(None);
    let now = fence_wait_telemetry_snapshot();
    let emit = LAST
        .try_lock()
        .map(|mut last| should_emit_periodic_fence_telemetry(&mut last, now))
        .unwrap_or(false);
    if emit {
        crate::xlog_info!("{}", format_fence_wait_telemetry(now));
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn fence_wait_withheld_count_for_test() -> u64 {
    FENCE_WAIT_WITHHELD_EVENTS.load(Ordering::Relaxed)
}

/// Poll pending title fences even when a title never requested a completed-value mirror.
pub(in crate::hle::d3d12x) fn poll_fence_downloads() {
    if !DOWNLOADS_PENDING.load(Ordering::Acquire) { return }
    let pending: Vec<_> = {
        let state = FENCE_DOWNLOADS.lock().unwrap();
        state.batches.iter().map(|batch| batch.fence.clone()).collect()
    };
    for fence in pending {
        let value = unsafe { super::super::real::native_fence_completed(&fence) };
        if value != u64::MAX {
            let _ = complete_fence_downloads(fence.as_raw() as usize, value);
        }
    }
}

#[cfg(test)]
mod wait_visibility_tests {
    #![cfg(feature = "t-d3d12x-sparse")]
    use super::*;

    static WAIT_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn wait_safe_fence_value_waits_for_concurrent_processing_and_never_exposes_early_value() {
        let _lock = WAIT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const FENCE: usize = 0x7E57_F001;
        let before_intercepted = FENCE_WAIT_INTERCEPTED.load(Ordering::Relaxed);
        let before_unaligned = FENCE_WAIT_UNALIGNED_RELEASES.load(Ordering::Relaxed);
        for serial in 1u64..=32 {
            // Seed safe watermark at `serial - 1` and hold `processing` on `FENCE` as if
            // `fence_x::poll_fence_downloads` is actively publishing a texture download batch.
            {
                let mut safe = SAFE_FENCE_VALUES.lock().unwrap();
                safe.insert(FENCE, serial - 1);
            }
            {
                let mut state = FENCE_DOWNLOADS.lock().unwrap();
                assert!(state.processing.insert(FENCE));
                DOWNLOADS_PENDING.store(true, Ordering::Release);
            }
            // Release `processing` from a worker thread shortly after the waiter blocks.
            let releaser = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(2));
                let mut state = FENCE_DOWNLOADS.lock().unwrap();
                state.processing.remove(&FENCE);
                note_safe_value(&mut SAFE_FENCE_VALUES.lock().unwrap(), FENCE, serial);
                DOWNLOADS_PENDING.store(state.any_pending(), Ordering::Release);
                FENCE_DOWNLOADS_CV.notify_all();
            });
            let outcome = wait_safe_fence_value_slices_with(
                FENCE,
                serial,
                std::time::Duration::from_secs(2),
                Some(1),
                || serial,
                || false,
                || false,
                || false,
            );
            assert_eq!(
                outcome,
                FenceVisibilityWait::Ready { visible: serial },
                "wait_safe_fence_value did not return Ready at {serial}"
            );
            // Immediate post-wait `safe_fence_value` query must also observe `>= serial`.
            let immediate = safe_fence_value(FENCE, serial);
            assert!(immediate >= serial, "immediate post-wait safe_fence_value {immediate} < {serial}");
            releaser.join().unwrap();
        }
        assert!(
            FENCE_WAIT_INTERCEPTED.load(Ordering::Relaxed) >= before_intercepted + 32,
            "intercepted counter must record hardware-ahead-of-visible waits"
        );
        assert_eq!(
            FENCE_WAIT_UNALIGNED_RELEASES.load(Ordering::Relaxed),
            before_unaligned,
            "aligned waits must record zero unaligned releases"
        );
        SAFE_FENCE_VALUES.lock().unwrap().remove(&FENCE);
    }

    #[test]
    fn wait_safe_fence_value_zero_budget_while_processing_counts_timeout_once() {
        let _lock = WAIT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const FENCE: usize = 0x7E57_F002;
        {
            SAFE_FENCE_VALUES.lock().unwrap().insert(FENCE, 4);
            let mut state = FENCE_DOWNLOADS.lock().unwrap();
            assert!(state.processing.insert(FENCE));
            DOWNLOADS_PENDING.store(true, Ordering::Release);
        }
        let before_timeouts = FENCE_WAIT_TIMEOUTS.load(Ordering::Relaxed);
        let before_intercepted = FENCE_WAIT_INTERCEPTED.load(Ordering::Relaxed);
        let outcome = wait_safe_fence_value_slices_with(
            FENCE,
            5,
            std::time::Duration::ZERO,
            Some(1),
            || 5,
            || false,
            || false,
            || false,
        );
        assert_eq!(outcome, FenceVisibilityWait::TimedOut { visible: 4 });
        assert_eq!(
            FENCE_WAIT_TIMEOUTS.load(Ordering::Relaxed),
            before_timeouts + 1,
            "zero-budget expiry during processing must increment FENCE_WAIT_TIMEOUTS exactly once"
        );
        assert!(
            FENCE_WAIT_INTERCEPTED.load(Ordering::Relaxed) >= before_intercepted + 1,
            "native ahead of visible must be recorded as intercepted"
        );
        // Cleanup
        let mut state = FENCE_DOWNLOADS.lock().unwrap();
        state.processing.remove(&FENCE);
        DOWNLOADS_PENDING.store(state.any_pending(), Ordering::Release);
        SAFE_FENCE_VALUES.lock().unwrap().remove(&FENCE);
    }

    #[test]
    fn wait_safe_fence_value_distinguishes_device_removed_worker_stopped_and_cancelled() {
        let _lock = WAIT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const FENCE: usize = 0x7E57_F003;
        {
            SAFE_FENCE_VALUES.lock().unwrap().insert(FENCE, 1);
            let mut state = FENCE_DOWNLOADS.lock().unwrap();
            assert!(state.processing.insert(FENCE));
            DOWNLOADS_PENDING.store(true, Ordering::Release);
        }
        let before_timeouts = FENCE_WAIT_TIMEOUTS.load(Ordering::Relaxed);
        let before_removed = FENCE_WAIT_DEVICE_REMOVED.load(Ordering::Relaxed);
        let before_stopped = FENCE_WAIT_WORKER_STOPPED.load(Ordering::Relaxed);
        let before_cancelled = FENCE_WAIT_CANCELLED.load(Ordering::Relaxed);

        let removed = wait_safe_fence_value_slices_with(
            FENCE,
            2,
            std::time::Duration::from_millis(50),
            Some(1),
            || 2,
            || true,
            || false,
            || false,
        );
        assert_eq!(removed, FenceVisibilityWait::DeviceRemoved { visible: u64::MAX });
        assert!(FENCE_WAIT_DEVICE_REMOVED.load(Ordering::Relaxed) >= before_removed + 1);

        let stopped = wait_safe_fence_value_slices_with(
            FENCE,
            2,
            std::time::Duration::from_millis(50),
            Some(1),
            || 2,
            || false,
            || true,
            || false,
        );
        assert_eq!(stopped, FenceVisibilityWait::WorkerStopped { visible: 1 });
        assert!(FENCE_WAIT_WORKER_STOPPED.load(Ordering::Relaxed) >= before_stopped + 1);

        let cancelled = wait_safe_fence_value_slices_with(
            FENCE,
            2,
            std::time::Duration::from_millis(50),
            Some(1),
            || 2,
            || false,
            || false,
            || true,
        );
        assert_eq!(cancelled, FenceVisibilityWait::Cancelled { visible: 1 });
        assert!(
            FENCE_WAIT_CANCELLED.load(Ordering::Relaxed) >= before_cancelled + 1,
            "cancelled wait must increment FENCE_WAIT_CANCELLED"
        );
        assert_eq!(
            FENCE_WAIT_TIMEOUTS.load(Ordering::Relaxed),
            before_timeouts,
            "removal, worker stop, and shutdown must not be miscounted as timeouts"
        );

        // Multi-slice retry keeps waiting across a timed-out slice and succeeds once released.
        // Synchronize on a test-private per-wait condvar triggered inside this wait's own
        // slice-timeout branch so parallel tests and Windows' 15.6 ms timer tick cannot race it.
        let slice_timed_out =
            std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let releaser_sig = std::sync::Arc::clone(&slice_timed_out);
        let releaser = std::thread::spawn(move || {
            let (lock, cvar) = &*releaser_sig;
            let guard = lock.lock().unwrap();
            let (guard, _) = cvar
                .wait_timeout_while(guard, std::time::Duration::from_secs(2), |timed_out| !*timed_out)
                .unwrap();
            let observed = *guard;
            drop(guard);
            let mut state = FENCE_DOWNLOADS.lock().unwrap();
            state.processing.remove(&FENCE);
            note_safe_value(&mut SAFE_FENCE_VALUES.lock().unwrap(), FENCE, 2);
            DOWNLOADS_PENDING.store(state.any_pending(), Ordering::Release);
            FENCE_DOWNLOADS_CV.notify_all();
            observed
        });
        let retried = wait_safe_fence_value_slices_with_hook(
            FENCE,
            2,
            std::time::Duration::from_millis(4),
            None,
            || 2,
            || false,
            || false,
            || false,
            |_slices| {
                let (lock, cvar) = &*slice_timed_out;
                *lock.lock().unwrap() = true;
                cvar.notify_all();
            },
        );
        assert!(
            releaser.join().unwrap(),
            "releaser hit 2s guard without observing a slice timeout on this wait"
        );
        assert_eq!(retried, FenceVisibilityWait::Ready { visible: 2 });
        assert!(
            FENCE_WAIT_TIMEOUTS.load(Ordering::Relaxed) >= before_timeouts + 1,
            "multi-slice wait must record at least one slice timeout before succeeding"
        );
        SAFE_FENCE_VALUES.lock().unwrap().remove(&FENCE);
    }

    #[test]
    fn positive_control_fence_wait_telemetry_counters_increment() {
        let _lock = WAIT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let before_unaligned = FENCE_WAIT_UNALIGNED_RELEASES.load(Ordering::Relaxed);
        let before_withheld = FENCE_WAIT_WITHHELD_EVENTS.load(Ordering::Relaxed);
        let before_fallbacks = FENCE_WAIT_WRAPPER_FALLBACKS.load(Ordering::Relaxed);

        // Aligned wake, device-removed wake, and withheld non-wake must NOT trip unaligned counter.
        assert!(!audit_fence_wait_release(0x7E57_F004, 10, 10, false, true));
        assert!(!audit_fence_wait_release(0x7E57_F004, 10, u64::MAX, true, true));
        assert!(!audit_fence_wait_release(0x7E57_F004, 10, 9, false, false));
        assert_eq!(FENCE_WAIT_UNALIGNED_RELEASES.load(Ordering::Relaxed), before_unaligned);

        // Deliberate unaligned release (woke title with visible < target while device healthy) MUST move counter.
        assert!(audit_fence_wait_release(0x7E57_F004, 10, 9, false, true));
        assert_eq!(FENCE_WAIT_UNALIGNED_RELEASES.load(Ordering::Relaxed), before_unaligned + 1);

        // Positive controls for withheld events and wrapper fallback counters.
        note_fence_wait_withheld_event();
        assert_eq!(FENCE_WAIT_WITHHELD_EVENTS.load(Ordering::Relaxed), before_withheld + 1);

        note_fence_wait_wrapper_fallback();
        assert_eq!(FENCE_WAIT_WRAPPER_FALLBACKS.load(Ordering::Relaxed), before_fallbacks + 1);
    }

    #[test]
    fn audit_uses_decision_visible_even_if_safe_value_advances_afterward() {
        let _lock = WAIT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const FENCE: usize = 0x7E57_F005;
        let before_unaligned = FENCE_WAIT_UNALIGNED_RELEASES.load(Ordering::Relaxed);
        {
            SAFE_FENCE_VALUES.lock().unwrap().insert(FENCE, 9);
            let mut state = FENCE_DOWNLOADS.lock().unwrap();
            assert!(state.processing.insert(FENCE));
            DOWNLOADS_PENDING.store(true, Ordering::Release);
        }
        // Snapshot the watermark seen at the release decision before concurrent progress.
        let decision_visible = safe_fence_value(FENCE, 10);
        assert_eq!(decision_visible, 9);

        // Concurrent worker advances visibility to target=10 BEFORE the audit runs.
        {
            let mut state = FENCE_DOWNLOADS.lock().unwrap();
            state.processing.remove(&FENCE);
            note_safe_value(&mut SAFE_FENCE_VALUES.lock().unwrap(), FENCE, 10);
            DOWNLOADS_PENDING.store(state.any_pending(), Ordering::Release);
        }
        assert_eq!(safe_fence_value(FENCE, 10), 10);

        // Auditing the decision-time `visible` (9) must still count the unaligned release even
        // though live `safe_fence_value` has already caught up to 10.
        assert!(audit_fence_wait_release(FENCE, 10, decision_visible, false, true));
        assert_eq!(FENCE_WAIT_UNALIGNED_RELEASES.load(Ordering::Relaxed), before_unaligned + 1);
        SAFE_FENCE_VALUES.lock().unwrap().remove(&FENCE);
    }

    #[test]
    fn periodic_fence_telemetry_emits_initial_zero_baseline_and_updates_on_change() {
        let mut last = None;
        let zeros = [0u64; 8];
        // First tick MUST emit an explicit zero baseline even when all counters are 0.
        assert!(should_emit_periodic_fence_telemetry(&mut last, zeros));
        // Unchanged second tick suppresses duplicate noise.
        assert!(!should_emit_periodic_fence_telemetry(&mut last, zeros));
        // Any counter movement triggers a fresh emission.
        let mut moved = zeros;
        moved[0] = 1;
        assert!(should_emit_periodic_fence_telemetry(&mut last, moved));
        assert!(!should_emit_periodic_fence_telemetry(&mut last, moved));
        let line = format_fence_wait_telemetry(moved);
        assert!(line.contains("intercepted=1"));
        assert!(line.contains("unaligned_releases=0"));
        assert!(line.contains("withheld_events=0"));
        assert!(line.contains("wrapper_fallbacks=0"));
    }
}

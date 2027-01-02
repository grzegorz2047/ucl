//! GPU-to-CPU readbacks, immediate writes (`ImmJob`), async readback queue/worker, `after_execute`, and `readback_now`.

use super::*;

/// A copy back on `State::rbq`: its list, its readback buffer, the `rb_fence` value it waits
/// for, the `rbq` fence value that marks it done, and the copies into the title's memory
/// (window address, offset in `buf`, bytes, `TileEntry::gen` of the address's tile then,
/// whether the bytes are from tracked GPU writes so changed CPU chunks may be overwritten:
/// `State::copy_back`).
pub(super) struct RbJob {
    pub(super) alloc: ID3D12CommandAllocator,
    pub(super) list: ID3D12GraphicsCommandList,
    pub(super) buf: ID3D12Resource,
    pub(super) ptr: *mut u8,
    pub(super) cap: usize,
    pub(super) rb_v: u64,
    pub(super) done_v: u64,
    pub(super) copies: Vec<(usize, usize, usize, u32, bool)>,
    /// the type of queue `list` is for (a copy back runs on the title's own queue)
    pub(super) ty: D3D12_COMMAND_LIST_TYPE,
    /// the title queue's fences for it (`State::rb_queue_fences`): the first reaches `rb_v` when
    /// the lists it follows are done, the second `done_v` when the copy is. None: `rb_fence` and
    /// the readback queue's fence (the form before)
    pub(super) fences: Option<(ID3D12Fence, ID3D12Fence)>,
    /// place among the submissions' jobs (`ReadbackQueue::job_seq`): copies and immediates land in it
    pub(super) seq: u64,
    /// Link epoch captured at submit preparation (`before_execute`) so remapped tiles refuse direct
    /// page views while an older tracked write copyback is still unlanded.
    pub(super) ran_link_epoch: u64,
}

// D3D12 objects and mapped readback staging pointers are free-threaded; mutated under mutexes.
unsafe impl Send for RbJob {}

/// In an immediate's byte count: the cell is a counter that the title's queues write in turn,
/// with values that only rise as they are recorded. A list that runs late – a retail title's
/// compute jobs, tens of frames after their recording when its submits are slow – writes an
/// earlier value over a later one; the title's CPU waits for "at least" the later one, which
/// was reached. The CPU's view keeps the larger value.
pub(in crate::hle::d3d12x) const IMM_KEEP_MAX: u8 = 0x80;

/// Immediates and page-view GPU write notices waiting for `fence >= value` (`fences.0`, title work
/// done on the GPU) before landing in CPU memory / `title_textures::KNOWN`.
pub(super) struct ImmJob {
    /// place among the copies back (`RbJob::seq`)
    pub(super) seq: u64,
    pub(super) fence: ID3D12Fence,
    pub(super) value: u64,
    /// (address, value, bytes, `TileEntry::gen` of the address's tile then, `mirror_src[tile]` or 0,
    /// whether the tile already held video memory visible to this submit so `sent` may be synced,
    /// `mirror_link_epoch[tile]` captured at recording)
    pub(super) writes: Vec<(usize, u64, u8, u32, usize, bool, u64)>,
    /// GPU writes that may have landed directly in CPU memory via a page view: `(window_va, c_va, len)`.
    pub(super) notes: Vec<(usize, usize, usize)>,
    /// Sparse fence value waited for by this submission (`ran_behind`), used on landing to detect
    /// a view that was replaced by a pool tile after this submission was prepared.
    pub(super) ran_behind: u64,
    /// Link epoch captured at submit preparation (`before_execute`); late pool readbacks only land
    /// when `mirror_link_epoch[w] <= ran_link_epoch`, and newer remaps refuse direct views while
    /// this job is unlanded.
    pub(super) ran_link_epoch: u64,
    /// Additional sorted unique window tiles touched by tracked writes of this submit that are not
    /// already covered by `notes` or an `RbJob`, kept until `fence >= value` lands.
    pub(super) write_tiles: Vec<usize>,
}

unsafe impl Send for ImmJob {}

/// Maximum total staging bytes allowed across timed-out direct `readback_now` jobs awaiting
/// late GPU fence completion before new `readback_now` calls fall back synchronously.
pub(super) const RETIRED_RB_CAP_BYTES: usize = READBACK_STAGING * 4;

/// A direct `readback_now` `RbJob` whose `Signal(fence_val)` succeeded on `State::queue` before
/// its CPU wait timed out. Kept alive until `fence >= fence_val` (and not `u64::MAX` device-lost)
/// so the GPU never accesses a freed/reset allocator or staging buffer, then recycled or dropped
/// without ever copying its stale bytes into CPU memory.
pub(super) struct RetiredRbJob {
    pub(super) job: RbJob,
    // Keep the registered handle valid until the delayed fence signal.
    pub(super) _pending_event: Option<TlsWaitEvent>,
    pub(super) fence: ID3D12Fence,
    pub(super) fence_val: u64,
    #[allow(dead_code)] // Retained for state-generation diagnostics/auditing.
    pub(super) generation: u64,
    pub(super) bytes: usize,
}

// D3D12 objects and mapped staging pointers are free-threaded; mutated under ReadbackQueue lock.
unsafe impl Send for RetiredRbJob {}

/// Async readback job queues and buffer pool under a pure leaf lock separate from `STATE`.
///
/// Strict 2-level DAG lock order (mathematically deadlock-free):
/// - `STATE` -> `ReadbackQueue` (mark `submitting` on plan prep, pop finished jobs, return recycled
///   `RbJob`s up to cap 32)
/// - `RbSubmit` -> `ReadbackQueue` (pop pooled `RbJob`, push newly submitted jobs & clear `submitting`)
/// - `STATE` and `RbSubmit` never nest; `ReadbackQueue` is never held across GPU fence spins,
///   `Condvar` waits (released while waiting), D3D12 COM calls, or `RbJob` drops.
pub(super) struct ReadbackQueue {
    /// fallback fence signalled on title queues (when a job has `fences: None`)
    pub(super) rb_fence: ID3D12Fence,
    /// fallback readback queue fence (when a job has `fences: None`)
    rbq_done: Option<ID3D12Fence>,
    /// submitted copies back, oldest first, and finished ones to reuse
    pub(super) rb_jobs: VecDeque<RbJob>,
    pub(super) rb_pool: Vec<RbJob>,
    /// Timed-out direct `readback_now` jobs awaiting late GPU fence completion before reuse/drop.
    pub(super) retired_rb_jobs: Vec<RetiredRbJob>,
    /// Total staging bytes currently parked in `retired_rb_jobs`.
    pub(super) retired_rb_bytes: usize,
    /// immediates of the title's submissions, oldest first, and the count that orders them
    /// with `rb_jobs`
    pub(super) imm_jobs: VecDeque<ImmJob>,
    pub(super) job_seq: u64,
    /// count of async readback plans prepared under `STATE` whose jobs have not yet been
    /// published (or cancelled on error) into `rb_jobs`/`imm_jobs`
    pub(super) submitting: usize,
    /// count of finished jobs currently popped and being landed into CPU memory under `STATE`
    /// (forces concurrent `settle_readbacks*` callers to synchronize on `STATE` before returning)
    pub(super) landing: usize,
    /// Tracked sparse-write tiles currently in flight before their `ImmJob`/`RbJob` is published
    /// into `imm_jobs`/`rb_jobs`: maps registration id -> `(sorted unique window tiles, link_epoch)`.
    pub(super) in_flight_writes: FxHashMap<u64, (Vec<usize>, u64)>,
    next_write_id: u64,
    /// Minimum submit link epoch of any tracked write whose async readback fence allocation failed
    /// after execution, so a newer remap onto another page cannot bypass attribution with a direct MAP.
    pub(super) untracked_write_min_epoch: FxHashMap<usize, u64>,
}

unsafe impl Send for ReadbackQueue {}

impl ReadbackQueue {
    pub(super) fn new(rb_fence: ID3D12Fence, rbq_done: Option<ID3D12Fence>) -> Self {
        Self {
            rb_fence,
            rbq_done,
            rb_jobs: VecDeque::new(),
            rb_pool: Vec::new(),
            retired_rb_jobs: Vec::new(),
            retired_rb_bytes: 0,
            imm_jobs: VecDeque::new(),
            job_seq: 0,
            submitting: 0,
            landing: 0,
            in_flight_writes: FxHashMap::default(),
            next_write_id: 0,
            untracked_write_min_epoch: FxHashMap::default(),
        }
    }

    pub(super) fn register_in_flight_writes(&mut self, tiles: Vec<usize>, epoch: u64) -> Option<u64> {
        if tiles.is_empty() {
            return None;
        }
        self.next_write_id = self.next_write_id.wrapping_add(1).max(1);
        let id = self.next_write_id;
        self.in_flight_writes.insert(id, (tiles, epoch));
        Some(id)
    }

    /// Whether any unlanded tracked GPU write (pre-after-execute, preparing/publishing, or queued
    /// in `imm_jobs`/`rb_jobs`) of an epoch older than `cur_epoch` targets window tile `w`.
    pub(super) fn has_older_tracked_write(&self, w: usize, cur_epoch: u64) -> bool {
        if self.untracked_write_min_epoch.get(&w).is_some_and(|&ep| ep < cur_epoch) {
            return true;
        }
        if self
            .in_flight_writes
            .values()
            .any(|(tiles, epoch)| *epoch < cur_epoch && tiles.binary_search(&w).is_ok())
        {
            return true;
        }
        if self.imm_jobs.iter().any(|job| {
            job.ran_link_epoch < cur_epoch
                && (job.notes.iter().any(|&(w_va, _, _)| (w_va & !(TILE - 1)) == w)
                    || job.write_tiles.binary_search(&w).is_ok())
        }) {
            return true;
        }
        self.rb_jobs.iter().any(|job| {
            job.ran_link_epoch < cur_epoch
                && job.copies.iter().any(|&(va, _, _, _, _)| (va & !(TILE - 1)) == w)
        })
    }

    /// Park a timed-out direct `readback_now` job whose `Signal(fence_val)` succeeded until the
    /// GPU fence catches up. Returns any prior `job.fences` so the caller drops them outside lock.
    pub(super) fn push_retired_rb_job(
        &mut self,
        mut job: RbJob,
        fence: ID3D12Fence,
        fence_val: u64,
        generation: u64,
        pending_event: Option<TlsWaitEvent>,
    ) -> Option<(ID3D12Fence, ID3D12Fence)> {
        job.copies.clear();
        let old_fences = job.fences.take();
        job.rb_v = 0;
        job.done_v = 0;
        job.seq = 0;
        job.ran_link_epoch = 0;
        let bytes = job.cap;
        self.retired_rb_bytes = self.retired_rb_bytes.saturating_add(bytes);
        self.retired_rb_jobs.push(RetiredRbJob {
            job, fence, fence_val, generation, bytes, _pending_event: pending_event,
        });
        old_fences
    }

    /// Reclaim every `RetiredRbJob` whose fence reached `fence_val` (excluding `u64::MAX`
    /// device-lost). Finished jobs are recycled into `rb_pool` (up to cap 32) or returned in
    /// `excess_jobs` together with retired `ID3D12Fence` handles to drop strictly outside lock.
    /// Never copies stale readback bytes back into CPU memory.
    pub(super) unsafe fn reap_retired_rb_jobs(&mut self) -> (Vec<RbJob>, Vec<ID3D12Fence>) {
        if self.retired_rb_jobs.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut excess_jobs = Vec::new();
        let mut retired_fences = Vec::new();
        let mut i = 0;
        while i < self.retired_rb_jobs.len() {
            let done = super::super::real::fence_completed(&self.retired_rb_jobs[i].fence);
            if done != u64::MAX && done >= self.retired_rb_jobs[i].fence_val {
                let retired = self.retired_rb_jobs.swap_remove(i);
                self.retired_rb_bytes = self.retired_rb_bytes.saturating_sub(retired.bytes);
                retired_fences.push(retired.fence);
                if self.rb_pool.len() < 32 {
                    self.rb_pool.push(retired.job);
                } else {
                    excess_jobs.push(retired.job);
                }
            } else {
                i += 1;
            }
        }
        (excess_jobs, retired_fences)
    }
}

/// Keeps a submission's tracked sparse-write tiles and submit link epoch visible in
/// `ReadbackQueue::in_flight_writes` from before `before_execute` releases `STATE` through native
/// `ExecuteCommandLists` and `readback_after_execute` (and clears automatically on abort/drop).
pub(in crate::hle::d3d12x) struct TrackedWriteGuard {
    pub(super) readbacks: Arc<SharedReadbacks>,
    pub(super) id: u64,
}

impl Drop for TrackedWriteGuard {
    fn drop(&mut self) {
        let mut rq = self.readbacks.lock().unwrap();
        rq.in_flight_writes.remove(&self.id);
    }
}

impl Drop for ReadbackQueue {
    fn drop(&mut self) {
        let left = self.rb_jobs.len() + self.imm_jobs.len();
        if left > 0 {
            RB_PENDING.fetch_sub(left, Ordering::Release);
        }
        // Any retired direct readback job whose GPU fence has not yet completed (or whose device
        // was removed) must not drop its allocator/staging buffer while GPU work may reference it.
        for retired in self.retired_rb_jobs.drain(..) {
            let done = unsafe { super::super::real::fence_completed(&retired.fence) };
            if done == u64::MAX || done < retired.fence_val {
                std::mem::forget(retired.job);
                std::mem::forget(retired._pending_event);
            }
        }
        self.retired_rb_bytes = 0;
    }
}

/// Shared `ReadbackQueue` plus a `Condvar` notified whenever an in-flight `prepare_after_execute`
/// plan finishes publishing or cancels, so settling callers observe the transition within their
/// existing wait budget without polling or holding `STATE`.
pub(super) struct SharedReadbacks {
    pub(super) queue: Mutex<ReadbackQueue>,
    pub(super) published: std::sync::Condvar,
}

impl SharedReadbacks {
    pub(super) fn new(rb_fence: ID3D12Fence, rbq_done: Option<ID3D12Fence>) -> Self {
        Self {
            queue: Mutex::new(ReadbackQueue::new(rb_fence, rbq_done)),
            published: std::sync::Condvar::new(),
        }
    }

    pub(super) fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, ReadbackQueue>> {
        self.queue.lock()
    }
}

/// Tracks one prepared `AsyncReadbackPlan` from `prepare_after_execute` (while `STATE` is still
/// held) until `submit_async_readback` either publishes its jobs or bails/drops. Holds a strong
/// `Arc<SharedReadbacks>` so `ReadbackQueue::drop` cannot run while a submission is in flight.
pub(super) struct SubmittingGuard {
    pub(super) readbacks: Arc<SharedReadbacks>,
    pub(super) active: bool,
    write_id: Option<u64>,
}

impl SubmittingGuard {
    fn begin_with_writes(readbacks: &Arc<SharedReadbacks>, write_tiles: Vec<usize>, ran_link_epoch: u64) -> Self {
        let mut rq = readbacks.lock().unwrap();
        rq.submitting += 1;
        RB_PENDING.fetch_add(1, Ordering::Release);
        let write_id = rq.register_in_flight_writes(write_tiles, ran_link_epoch);
        Self { readbacks: Arc::clone(readbacks), active: true, write_id }
    }

    /// Atomically replace the pending submission token with `added` queued jobs under `rq`.
    pub(super) fn finish(mut self, rq: &mut ReadbackQueue, added: usize) {
        if let Some(id) = self.write_id.take() {
            rq.in_flight_writes.remove(&id);
        }
        rq.submitting -= 1;
        self.active = false;
        if added > 1 {
            RB_PENDING.fetch_add(added - 1, Ordering::Release);
        } else if added == 0 {
            RB_PENDING.fetch_sub(1, Ordering::Release);
        }
    }

    /// Record that a post-execute async readback could not allocate its tracking fences, so newer
    /// remaps on `tiles` refuse direct page views instead of losing attribution.
    fn abort_untracked(mut self, tiles: &[usize], ran_link_epoch: u64) {
        let mut rq = self.readbacks.lock().unwrap();
        if let Some(id) = self.write_id.take() {
            rq.in_flight_writes.remove(&id);
        }
        for &w in tiles {
            rq.untracked_write_min_epoch
                .entry(w)
                .and_modify(|min_ep| *min_ep = (*min_ep).min(ran_link_epoch))
                .or_insert(ran_link_epoch);
        }
        if self.active {
            rq.submitting -= 1;
            self.active = false;
            RB_PENDING.fetch_sub(1, Ordering::Release);
        }
        drop(rq);
        self.readbacks.published.notify_all();
    }
}

impl Drop for SubmittingGuard {
    fn drop(&mut self) {
        if self.active || self.write_id.is_some() {
            let mut rq = self.readbacks.lock().unwrap();
            if let Some(id) = self.write_id.take() {
                rq.in_flight_writes.remove(&id);
            }
            if self.active {
                rq.submitting -= 1;
                self.active = false;
                RB_PENDING.fetch_sub(1, Ordering::Release);
            }
            drop(rq);
            self.readbacks.published.notify_all();
        }
    }
}

/// Per-queue async readback submission state, locked outside `STATE` so `readback_after_execute`
/// records `CopyBufferRegion` / `pc_execute` / `Signal` without blocking `STATE`.
pub(super) struct RbSubmit {
    pub(super) dev: ID3D12Device,
    /// title queue -> the two fences it signals around a copy back, and the last value. One set
    /// a queue: with one fence for all, a queue that got to its Signal first let the copies of a
    /// queue still waiting run early
    pub(super) rb_queue_fences: FxHashMap<usize, (ID3D12Fence, ID3D12Fence, u64)>,
}

unsafe impl Send for RbSubmit {}

impl RbSubmit {
    pub(super) fn new(dev: ID3D12Device) -> Self {
        Self { dev, rb_queue_fences: FxHashMap::default() }
    }
}

enum ReadyJob {
    Imm(ImmJob),
    Rb(RbJob),
}

#[derive(Clone, Copy)]
pub(super) struct RbChunk {
    pub(super) win: usize,
    pub(super) va: usize,
    pub(super) len: usize,
    pub(super) gen: u32,
    pub(super) gpu_written: bool,
}

pub(super) fn parse_land_shader_copies_enabled(raw: Option<&str>) -> bool {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on"),
        None => false,
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_LAND_SHADER_COPIES_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Opt-in flag (`UCL_LAND_SHADER_COPIES=1`, default OFF): after a submit, read back pool-copy
/// tiles (`mapped`, `e.src != 0`) asked in `MIRROR_WRITE_ASKS` with `gpu_written = false` so
/// shader-written copies land in the title's CPU page without clobbering changed 64 B CPU chunks.
pub(super) fn land_shader_copies_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_LAND_SHADER_COPIES_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("UCL_LAND_SHADER_COPIES").ok();
        let on = parse_land_shader_copies_enabled(raw.as_deref());
        if on {
            crate::xlog_info!(
                "sparse: UCL_LAND_SHADER_COPIES=1 (shader-written pool copies read back with gpu_written=false)"
            );
        }
        on
    })
}

/// True when `UCL_LAND_SHADER_COPIES=1` and this thread's submit preparation recorded shader
/// write asks (`MIRROR_WRITE_ASKS`).
pub fn has_shader_copy_readbacks() -> bool {
    land_shader_copies_enabled() && has_shader_writes_asked()
}

/// Subtract sorted non-overlapping `cover` ranges from sorted non-overlapping `src` ranges.
pub(super) fn subtract_sorted_ranges(
    src: &[(usize, usize)],
    cover: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    if src.is_empty() || cover.is_empty() {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity(src.len());
    let mut ci = 0usize;
    for &(sa, sn) in src {
        if sn == 0 {
            continue;
        }
        let mut cur = sa;
        let send = sa.saturating_add(sn);
        while ci < cover.len() && cover[ci].0.saturating_add(cover[ci].1) <= cur {
            ci += 1;
        }
        let mut j = ci;
        while j < cover.len() && cur < send {
            let ca = cover[j].0;
            let cend = ca.saturating_add(cover[j].1);
            if ca >= send {
                break;
            }
            if ca > cur {
                out.push((cur, ca - cur));
            }
            cur = cur.max(cend);
            j += 1;
        }
        if cur < send {
            out.push((cur, send - cur));
        }
    }
    out
}

pub(super) struct AsyncReadbackPlan {
    pub(super) rb_submit: Arc<Mutex<RbSubmit>>,
    pub(super) readbacks: Arc<SharedReadbacks>,
    pub(super) windows: Vec<(usize, ID3D12Resource)>,
    pub(super) batches: Vec<Vec<RbChunk>>,
    pub(super) imm: Vec<(usize, u64, u8, u32, usize, bool, u64)>,
    pub(super) notes: Vec<(usize, usize, usize)>,
    pub(super) ran_behind: u64,
    pub(super) ran_link_epoch: u64,
    pub(super) write_tiles: Vec<usize>,
    extra_write_tiles: Vec<usize>,
    pub(super) submitting: SubmittingGuard,
}

/// How far `drain_readbacks` goes
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Drain {
    /// only copies the GPU has finished
    #[cfg(test)]
    Finished,
    /// also those whose title work is done (waiting for the copy itself): before a CPU read
    /// the title made sure of, e.g. after its wait for the value a list wrote
    TitleDone,
}

impl Drop for RbJob {
    fn drop(&mut self) {
        super::super::submit_markers::forget_list(self.list.as_raw());
    }
}

impl State {
    /// Commit the 64 KiB lazy page holding `addr` before UCL writes to it with `STATE` held
    /// (`copy_back` and `store_imm`).
    ///
    /// Uses `lazy::try_commit` (which releases `LAZY` and keeps the mark on failure) so we never
    /// fault into the VEH handler while holding `STATE`, loops in-place view reclamation on `self`,
    /// then performs the atomic `LAZY.write()` ballast pass (`lazy::try_commit_or_ballast`) and
    /// ends the process only if nothing frees memory.
    pub(super) unsafe fn ensure_lazy_for_write(&mut self, addr: usize, what: &str) {
        let page = addr & !(TILE - 1);
        if !crate::hle::kernelx::lazy::uncommitted(page) {
            return;
        }
        let mut deadline: Option<std::time::Instant> = None;
        loop {
            match crate::hle::kernelx::lazy::try_commit(page) {
                Ok(_) => return,
                Err(_) => {
                    let dl = *deadline.get_or_insert_with(|| {
                        std::time::Instant::now() + crate::hle::kernelx::lazy::reclaim_fatal_limit()
                    });
                    let rem = dl.saturating_duration_since(std::time::Instant::now());
                    if !rem.is_zero() && self.reclaim_views_under_state(rem) {
                        continue;
                    }
                    break;
                }
            }
        }
        if let Err(err) = crate::hle::kernelx::lazy::try_commit_or_ballast(page) {
            crate::hle::kernelx::lazy::commit_failed(page, TILE, err, what);
        }
    }

    /// `len` bytes from readback memory `p + off` into the title's `dst` (committed pages only, in
    /// one tile), a window address: they land at its tile's CPU address, if the tile's memory is
    /// what it was when the copy was recorded (`gen`, `TileEntry::gen`). One shown over another
    /// CPU view since, or with a page decommitted (and maybe committed again), is left out: what
    /// the GPU had there before is not that memory's. (A tile of the window's own lands as before.)
    /// `gpu_written`: the bytes are what the GPU's commands wrote (`land_page`): they land in a
    /// chunk the CPU changed too.
    pub(super) unsafe fn copy_back(&mut self, p: *mut u8, dst: usize, off: usize, len: usize, gen: u32, gpu_written: bool) {
        if len == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
        let any_lazy = crate::hle::kernelx::lazy::any_sparse_marked();
        let deep_stats = super::super::write_watch_stats::deep();
        let mut at = dst;
        let mut src_off = off;
        let end = dst + len;
        while at < end {
            let t = at & !(TILE - 1);
            let tile_end = (t + TILE).min(end);
            let tile_len = tile_end - at;
            // Fast path when no lazy sparse pages exist (or this tile's CPU address is not lazy):
            // one single `self.mapped.get_mut(&t)` lookup and one `bump_sent_rev()` per 64 KiB tile
            // instead of two lookups per 4 KiB page.
            let lazy_commit_addr = if any_lazy {
                match self.mapped.get(&t).filter(|e| e.pool != LAZY) {
                    Some(entry) if entry.gen == gen => {
                        let here = entry.cpu(t);
                        if crate::hle::kernelx::lazy::sparse_is_marked(here) {
                            let mut need_commit = false;
                            let mut pg_at = at;
                            let mut pg_src = src_off;
                            while pg_at < tile_end {
                                let pg = pg_at & !(PAGE - 1);
                                let idx = (pg - t) / PAGE;
                                let step = (pg + PAGE).min(tile_end) - pg_at;
                                let source = std::slice::from_raw_parts(p.add(pg_src), step);
                                if entry.holes & (1u16 << idx) == 0 {
                                    let zeros_onto_lazy = entry.sent[idx]
                                        .as_deref()
                                        .map_or(true, |sent| sent.iter().all(|h| *h == ZERO_HASH))
                                        && source.iter().all(|&b| b == 0);
                                    if !zeros_onto_lazy {
                                        need_commit = true;
                                        break;
                                    }
                                } else if source.iter().any(|&b| b != 0) {
                                    crate::hle::kernelx::page_log::note("GPU bytes left out: the tile's memory changed since the copy", pg_at, 0, 0);
                                }
                                pg_at += step;
                                pg_src += step;
                            }
                            if !need_commit {
                                at = tile_end;
                                src_off += tile_len;
                                continue;
                            }
                            Some(here)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            } else {
                None
            };
            if let Some(here) = lazy_commit_addr {
                self.ensure_lazy_for_write(here, "GPU copy back into a lazy page");
            }
            if let Some(entry) = self.mapped.get_mut(&t).filter(|e| e.pool != LAZY) {
                if entry.gen != gen {
                    if std::slice::from_raw_parts(p.add(src_off), tile_len).iter().any(|&b| b != 0) {
                        let mut pg_at = at;
                        let mut pg_src = src_off;
                        while pg_at < tile_end {
                            let pg = pg_at & !(PAGE - 1);
                            let step = (pg + PAGE).min(tile_end) - pg_at;
                            if std::slice::from_raw_parts(p.add(pg_src), step).iter().any(|&b| b != 0) {
                                crate::hle::kernelx::page_log::note("GPU bytes left out: the tile's memory changed since the copy", pg_at, 0, 0);
                            }
                            pg_at += step;
                            pg_src += step;
                        }
                    }
                } else {
                    let here = entry.cpu(t);
                    let holes = entry.holes;
                    let mut tile_sent_changed = false;
                    let mut pg_at = at;
                    let mut pg_src = src_off;
                    while pg_at < tile_end {
                        let pg = pg_at & !(PAGE - 1);
                        let idx = (pg - t) / PAGE;
                        let step = (pg + PAGE).min(tile_end) - pg_at;
                        let source = std::slice::from_raw_parts(p.add(pg_src), step);
                        if holes & (1u16 << idx) == 0 {
                            let page = std::slice::from_raw_parts_mut((here + (pg - t)) as *mut u8, PAGE);
                            let landed = land_page_fast(
                                &mut entry.sent[idx],
                                page,
                                pg_at - pg,
                                source,
                                gpu_written,
                                #[cfg(target_arch = "x86_64")]
                                use_avx2,
                            );
                            if landed.wrote_page {
                                tile_sent_changed = true;
                                crate::hle::kernelx::page_log::gpu_landed(pg, here + (pg - t));
                                if deep_stats && self.own_pages.len() < OWN_PAGES_MAX {
                                    self.own_pages.push(here + (pg - t));
                                }
                            } else if landed.updated_sent {
                                tile_sent_changed = true;
                            }
                        } else if source.iter().any(|&b| b != 0) {
                            crate::hle::kernelx::page_log::note("GPU bytes left out: the tile's memory changed since the copy", pg_at, 0, 0);
                        }
                        pg_at += step;
                        pg_src += step;
                    }
                    if tile_sent_changed {
                        entry.bump_sent_rev();
                    }
                }
            }
            at = tile_end;
            src_off += tile_len;
        }
    }

    fn note_dropped_imm(&mut self, va: usize, value: u64) {
        self.counts.imm_dropped += 1;
        static DROPPED: AtomicU64 = AtomicU64::new(0);
        let k = DROPPED.fetch_add(1, Ordering::Relaxed) + 1;
        if k.is_power_of_two() {
            crate::xlog_info!("sparse: {k} immediates so far left out – tile has no live backing or changed ({value:#x} for {va:#x})");
        }
    }

    /// An immediate the GPU wrote at `va` (`bytes`: 4 or 8), into the title's memory there (at the
    /// tile's CPU address), if it is the memory it was when the immediate was recorded (`gen`, as
    /// in `copy_back`), or directly via its linked CPU view (`link`) when the GPU-view tile had
    /// no mapped pool tile (`gen == 0`) and its binding epoch (`recorded_epoch`) has not changed.
    /// `in_pool` is true only when the tile already had video memory visible to the submission
    /// that wrote the immediate, so `sent` may be kept in sync.
    pub(super) unsafe fn store_imm(&mut self, va: usize, value: u64, bytes: u8, gen: u32, link: usize, in_pool: bool, recorded_epoch: u64) {
        let pg = va & !(PAGE - 1);
        let t = pg & !(TILE - 1);
        let page_bit = 1u16 << ((pg - t) / PAGE);
        let same_epoch = || recorded_epoch != 0 && self.mirror_link_epoch.get(&t).copied().unwrap_or(0) == recorded_epoch;
        let current_link = || self.mirror_src.get(&t).copied().filter(|&s| s != 0);
        let (cpu, sync_sent) = if let Some(e) = self.mapped.get(&t) {
            if e.holes & page_bit == 0 && e.gen == gen {
                (e.cpu(t) + (va - t), in_pool)
            } else if e.holes & page_bit == 0
                && gen == 0
                && link != 0
                && same_epoch()
                && current_link().is_some_and(|now| e.src == now)
            {
                // The tile appeared after recording for the same logical page (including after a
                // whole-page move whose link epoch `retarget(whole)` preserved); the GPU's
                // WriteBufferImmediate ran before this tile existed, so leave `sent` unsynced.
                (e.cpu(t) + (va - t), false)
            } else {
                self.note_dropped_imm(va, value);
                return;
            }
        } else if let Some(now) = (gen == 0 && link != 0 && same_epoch()).then(current_link).flatten() {
            if self.holes_now(&[now])[0] & page_bit == 0 {
                // Only immediates recorded without a mapped pool tile (`gen == 0`) whose link epoch
                // still matches may fall back to the live link (including after a whole-page move
                // preserved by `retarget(whole)`).
                self.counts.imm_without_tile += 1;
                (now + (va - t), false)
            } else {
                self.note_dropped_imm(va, value);
                return;
            }
        } else {
            self.note_dropped_imm(va, value);
            return;
        };
        // (a zero onto a page committed on first use and still not: what it holds already)
        if value == 0 && crate::hle::kernelx::lazy::sparse_is_marked(cpu) {
            return;
        }
        self.ensure_lazy_for_write(cpu, "GPU immediate into a lazy page");
        // (a chunk the title's CPU wrote since it was last sent keeps its state: it goes up with the
        // next look, with this value in it)
        let clean = sync_sent && self.chunk_clean(va);
        crate::hle::kernelx::page_log::small_write("immediate", va, cpu, value, bytes & 0x7f);
        match bytes & 0x7f {
            4 => (*(cpu as *const std::sync::atomic::AtomicU32)).store(value as u32, Ordering::Release),
            8 if bytes & IMM_KEEP_MAX != 0 => {
                if (*(cpu as *const AtomicU64)).fetch_max(value, Ordering::AcqRel) > value {
                    static LATE: AtomicU64 = AtomicU64::new(0);
                    let k = LATE.fetch_add(1, Ordering::Relaxed) + 1;
                    if k.is_power_of_two() {
                        crate::xlog_info!("sparse: {k} immediates so far left out – their cell is a counter that held a later value ({value:#x} for {va:#x})");
                    }
                    return;
                }
            }
            8 => (*(cpu as *const AtomicU64)).store(value, Ordering::Release),
            _ => return,
        }
        if self.own_pages.len() < OWN_PAGES_MAX && super::super::write_watch_stats::deep() {
            self.own_pages.push(cpu & !(PAGE - 1));
        }
        if clean {
            self.sync_sent_range(va, (bytes & 0x7f) as usize);
        }
    }

    /// A copy back's list and a readback buffer of at least `need` bytes (reused when one fits).
    #[cfg(test)]
    pub(super) unsafe fn rb_job(&self, need: usize, ty: D3D12_COMMAND_LIST_TYPE) -> Option<RbJob> {
        take_or_alloc_rb_job(&self.dev, &self.readbacks, need, ty)
    }

    /// Reclaim completed timed-out direct `readback_now` jobs into `rb_pool`, returning any excess
    /// `RbJob`s above pool cap to drop outside locks.
    #[cfg(test)]
    pub(super) unsafe fn reap_retired_rb_jobs(&mut self) -> Vec<RbJob> {
        let (excess, fences) = self.readbacks.lock().unwrap().reap_retired_rb_jobs();
        drop(fences);
        excess
    }

    /// Pop every finished `imm_job` and `rb_job` from `self.readbacks` in strict ascending `seq`
    /// order, land them into CPU memory under `&mut self` (`STATE`), recycle finished `RbJob`s up
    /// to cap 32, and return any excess `RbJob`s so the caller drops them outside all locks.
    pub(super) unsafe fn land_finished_readbacks(&mut self) -> Vec<RbJob> {
        let (ready, mut excess, reaped_fences): (Vec<ReadyJob>, Vec<RbJob>, Vec<ID3D12Fence>) = {
            let mut rq = self.readbacks.lock().unwrap();
            let (reaped_excess, reaped_fences) = rq.reap_retired_rb_jobs();
            let rbq_done = rq.rbq_done.clone();
            let mut out = Vec::new();
            let mut i = 0;
            let mut k = 0;
            loop {
                // the immediates of submissions before the next copy back first
                while k < rq.imm_jobs.len() && rq.rb_jobs.get(i).is_none_or(|j| rq.imm_jobs[k].seq < j.seq) {
                    if super::super::real::fence_completed(&rq.imm_jobs[k].fence) < rq.imm_jobs[k].value {
                        k += 1;
                        continue;
                    }
                    let Some(job) = rq.imm_jobs.remove(k) else { break };
                    out.push(ReadyJob::Imm(job));
                }
                if i >= rq.rb_jobs.len() {
                    break;
                }
                let done = {
                    let j = &rq.rb_jobs[i];
                    match (&j.fences, &rbq_done) {
                        (Some((_, b)), _) => super::super::real::fence_completed(b) >= j.done_v,
                        (None, Some(d)) => super::super::real::fence_completed(d) >= j.done_v,
                        (None, None) => false,
                    }
                };
                if !done {
                    i += 1;
                    continue;
                }
                let Some(job) = rq.rb_jobs.remove(i) else { break };
                out.push(ReadyJob::Rb(job));
            }
            if !out.is_empty() {
                rq.landing += out.len();
            }
            (out, reaped_excess, reaped_fences)
        };
        drop(reaped_fences);
        if ready.is_empty() {
            return excess;
        }
        let landed_n = ready.len();
        let mut recycled: Vec<RbJob> = Vec::new();
        let mut late_pool_ranges: Vec<(usize, usize)> = Vec::new();
        let mut late_seen: FxHashSet<(usize, usize)> = FxHashSet::default();
        let mut deferred_notes: Vec<(usize, usize)> = Vec::new();
        let mut late_jobs: usize = 0;
        for item in ready {
            match item {
                ReadyJob::Imm(job) => {
                    for &(va, value, bytes, gen, link, in_pool, recorded_epoch) in &job.writes {
                        self.store_imm(va, value, bytes, gen, link, in_pool, recorded_epoch);
                    }
                    let mut job_has_late = false;
                    for &(w_va, c_va, len) in &job.notes {
                        let w = w_va & !(TILE - 1);
                        let off = w_va - w;
                        let moved_c = self
                            .mirror_src
                            .get(&w)
                            .copied()
                            .map(|ms| ms + off)
                            .filter(|&ms_va| ms_va != c_va);
                        if moved_c.is_some() {
                            if let Some(pv) = self.page_views.as_mut() {
                                pv.counts.moved_with_notice_open += 1;
                            }
                        }
                        let pool_replaced = self.mapped.get(&w).is_some_and(|e| {
                            e.pool != LAZY && e.src != 0 && job.ran_behind < e.not_before
                        }) && !self.pending.contains(&w)
                            && !self.fill.contains(&w)
                            && self.to_zero.range((w, 0)..(w + TILE, 0)).next().is_none();
                        let same_binding = self
                            .mirror_link_epoch
                            .get(&w)
                            .is_some_and(|&epoch| epoch <= job.ran_link_epoch);
                        if pool_replaced && same_binding {
                            job_has_late = true;
                            if late_seen.insert((w_va, len)) {
                                late_pool_ranges.push((w_va, len));
                                if let Some(pv) = self.page_views.as_mut() {
                                    pv.counts.late_pool_readback += 1;
                                }
                            }
                            deferred_notes.push((c_va, len));
                            if let Some(ms_va) = moved_c {
                                deferred_notes.push((ms_va, len));
                            }
                        } else {
                            if pool_replaced && !same_binding {
                                if let Some(pv) = self.page_views.as_mut() {
                                    pv.counts.late_pool_dropped_epoch += 1;
                                }
                            }
                            super::super::title_textures::gpu_wrote(c_va, len);
                            if let Some(ms_va) = moved_c {
                                super::super::title_textures::gpu_wrote(ms_va, len);
                            }
                        }
                    }
                    if job_has_late {
                        late_jobs += 1;
                    } else {
                        RB_PENDING.fetch_sub(1, Ordering::Release);
                    }
                }
                ReadyJob::Rb(mut job) => {
                    let copies = std::mem::take(&mut job.copies);
                    for &(dst, off, len, gen, gpu_written) in &copies {
                        // (tracked GPU writes land with `gpu_written=true`; shader-written pool
                        // copies land with `gpu_written=false` so changed 64 B CPU chunks stay)
                        self.copy_back(job.ptr, dst, off, len, gen, gpu_written);
                    }
                    TILE_WORK[3].fetch_add(copies.iter().map(|c| c.2 as u64).sum(), Ordering::Relaxed);
                    RB_PENDING.fetch_sub(1, Ordering::Release);
                    job.copies = copies;
                    job.copies.clear();
                    job.ran_link_epoch = 0;
                    recycled.push(job);
                }
            }
        }
        let done_now = landed_n - late_jobs;
        if done_now > 0 || !recycled.is_empty() {
            let mut rq = self.readbacks.lock().unwrap();
            rq.landing -= done_now;
            for job in recycled {
                // (a burst of copies back does not keep its buffers for good: each is up to 16 MiB of
                // host memory; excess jobs drop outside all locks)
                if rq.rb_pool.len() < 32 {
                    rq.rb_pool.push(job);
                } else {
                    excess.push(job);
                }
            }
        }
        // Any tracked write whose view was replaced by a pool tile after this submission prepared
        // may have landed only in the pool tile: copy back once synchronously inside this STATE
        // hold (with `gpu_written = false` so newer CPU writes stay intact) and notify `KNOWN`
        // once the bytes are in place. Keep `late_jobs` counted in both `RB_PENDING` and
        // `rq.landing` until after the readback and deferred notices complete.
        if !late_pool_ranges.is_empty() {
            #[cfg(test)]
            tests::run_before_late_readback_hook();
            excess.extend(self.readback_ranges(&late_pool_ranges, false));
            for &(c_va, len) in &deferred_notes {
                super::super::title_textures::gpu_wrote(c_va, len);
            }
        }
        if late_jobs > 0 {
            RB_PENDING.fetch_sub(late_jobs, Ordering::Release);
            self.readbacks.lock().unwrap().landing -= late_jobs;
        }
        excess
    }

    /// Land submitted copies back in the title's memory as far as `how` says (test helper on a
    /// standalone `State` without global `STATE`).
    #[cfg(test)]
    pub(super) unsafe fn drain_readbacks(&mut self, how: Drain) -> Vec<RbJob> {
        self.drain_readbacks_spin(how, 2000)
    }

    #[cfg(test)]
    unsafe fn drain_readbacks_spin(&mut self, how: Drain, spin_us: u128) -> Vec<RbJob> {
        if wait_and_check_ready(&self.readbacks, how, spin_us, None) != ReadyCheck::LandNow {
            return Vec::new();
        }
        self.land_finished_readbacks()
    }

    /// Copy `ranges` (address, bytes) from sparse VRAM back into the CPU view and refresh
    /// `sent` hashes. Caller has already ordered `self.queue` after any GPU writes if needed.
    /// `gpu_written`: the ranges are bytes the GPU's commands wrote (`land_page`).
    /// Returns any excess recycled `RbJob`s for the caller to drop outside `STATE`.
    pub(super) unsafe fn readback_ranges(&mut self, ranges: &[(usize, usize)], gpu_written: bool) -> Vec<RbJob> {
        self.readback_ranges_with(ranges, gpu_written, None)
    }

    pub(super) unsafe fn readback_ranges_with(&mut self, ranges: &[(usize, usize)], gpu_written: bool, ran_behind: Option<u64>) -> Vec<RbJob> {
        self.flush_pending();
        // copies back of earlier submissions first: their data is older than this one's
        let excess = self.land_finished_readbacks();
        let Some((rb, p)) = self.readback_buf() else { return excess };
        let mut pending: Vec<(usize, usize, usize, u32)> = Vec::new(); // (va, rb_off, chunk, gen of its tile)
        let mut used = 0usize;
        let mut open = false;
        let mut cur_copy: Option<(usize, usize, usize, usize)> = None; // coalesced (wi, va, off, len)
        let mut last_wi: Option<usize> = None;
        let flush_and_copy = |s: &mut State, open: &mut bool, pending: &mut Vec<(usize, usize, usize, u32)>, used: &mut usize, p: *mut u8| -> bool {
            if *open {
                *open = false;
                let Ok(()) = super::super::submit_markers::close_ucl_list(&s.rb_list, super::super::submit_markers::OpKind::Copy) else { return false };
                let Ok(l) = s.rb_list.cast::<ID3D12CommandList>() else { return false };
                if super::super::sparse_submit_ring::on() {
                    // (before the execute, as `submit_slot`'s: the ranges it reads)
                    let mut tally = super::super::sparse_submit_ring::Tally::default();
                    let mut tally_wi: Option<usize> = None;
                    for &(va, _, len, _) in pending.iter() {
                        if let Some(wi) = s.window_index_cached(va, &mut tally_wi) {
                            tally.copy(s.windows[wi].0, va, len);
                        }
                    }
                    s.note_list(super::super::sparse_submit_ring::Kind::Readback, super::super::sparse_submit_ring::NO_SLOT, &mut tally, s.value + 1);
                }
                super::super::title_textures::own_work(|| {
                    super::super::real::native_queue_execute(&s.queue, &l);
                });
                s.signal();
                s.rb_last_fence = s.value;
                if !s.wait_for(s.value) {
                    pending.clear();
                    *used = 0;
                    return false;
                }
                s.reclaim_ring();
            }
            for &(dst, off, len, gen) in pending.iter() {
                s.copy_back(p, dst, off, len, gen, gpu_written);
            }
            pending.clear();
            *used = 0;
            true
        };
        for &(a, n) in ranges {
            if n == 0 {
                continue;
            }
            let mut done = 0usize;
            while done < n {
                let cur = a + done;
                let tile = cur & !(TILE - 1);
                let Some(wi) = self.window_index_cached(cur, &mut last_wi) else { break };
                let b = self.windows[wi].0;
                let win_len = self.window_sizes.get(wi).copied().unwrap_or(crate::gpu::uma::WINDOW);
                let to_tile_end = (tile + TILE) - cur;
                // (a tile with no video memory has nothing to copy back: the GPU's writes there went
                // nowhere, and a tile it got now would hold what another address left in it)
                let Some((gen, not_before, is_view)) = self.mapped.get(&tile).filter(|e| e.pool != LAZY).map(|e| (e.gen, e.not_before, e.src != 0)) else {
                    done += (n - done).min(to_tile_end);
                    continue;
                };
                if ran_behind.is_some_and(|rb| rb < not_before) {
                    if is_view {
                        self.counts.early_copy_view += 1;
                    } else {
                        self.counts.early_copy_own += 1;
                    }
                    done += (n - done).min(to_tile_end);
                    continue;
                }
                if used == READBACK_STAGING {
                    if let Some((cwi, cva, coff, clen)) = cur_copy.take() {
                        let cbase = self.windows[cwi].0;
                        self.rb_list.CopyBufferRegion(&rb, coff as u64, &self.windows[cwi].1, (cva - cbase) as u64, clen as u64);
                    }
                    if !flush_and_copy(self, &mut open, &mut pending, &mut used, p) {
                        return excess;
                    }
                }
                let to_win_end = (b + win_len) - cur;
                let chunk = (n - done).min(READBACK_STAGING - used).min(to_tile_end).min(to_win_end);
                if !open {
                    if !self.wait_for(self.rb_last_fence)
                        || self.rb_alloc.Reset().is_err()
                        || super::super::submit_markers::reset_ucl_list(&self.dev, &self.rb_list, &self.rb_alloc, "sparse-readback").is_err()
                    {
                        return excess;
                    }
                    open = true;
                }
                match cur_copy {
                    Some((cwi, cva, coff, clen)) if cwi == wi && cva + clen == cur && coff + clen == used => {
                        cur_copy = Some((cwi, cva, coff, clen + chunk));
                    }
                    prev => {
                        if let Some((cwi, cva, coff, clen)) = prev {
                            let cbase = self.windows[cwi].0;
                            self.rb_list.CopyBufferRegion(&rb, coff as u64, &self.windows[cwi].1, (cva - cbase) as u64, clen as u64);
                        }
                        cur_copy = Some((wi, cur, used, chunk));
                    }
                }
                pending.push((cur, used, chunk, gen));
                used += chunk;
                done += chunk;
            }
        }
        if let Some((cwi, cva, coff, clen)) = cur_copy.take() {
            let cbase = self.windows[cwi].0;
            self.rb_list.CopyBufferRegion(&rb, coff as u64, &self.windows[cwi].1, (cva - cbase) as u64, clen as u64);
        }
        if open {
            let _ = flush_and_copy(self, &mut open, &mut pending, &mut used, p);
        }
        excess
    }
}

/// Pop a pooled `RbJob` of at least `need` bytes for `ty` under the leaf `readbacks` lock, or
/// allocate a new one on `dev` outside both `STATE` and `readbacks`. Reaps any finished timed-out
/// retired direct readback jobs before checking the pool and drops COM handles outside lock.
pub(super) unsafe fn take_or_alloc_rb_job(dev: &ID3D12Device, readbacks: &SharedReadbacks, need: usize, ty: D3D12_COMMAND_LIST_TYPE) -> Option<RbJob> {
    let (found, excess, fences) = {
        let mut rq = readbacks.lock().unwrap();
        let (excess, fences) = rq.reap_retired_rb_jobs();
        let found_idx = rq
            .rb_pool
            .iter()
            .enumerate()
            .filter(|(_, j)| j.cap >= need && j.ty == ty)
            .min_by_key(|(_, j)| j.cap)
            .map(|(i, _)| i);
        let found = found_idx.map(|i| rq.rb_pool.swap_remove(i));
        (found, excess, fences)
    };
    drop(fences);
    drop(excess);
    if let Some(job) = found {
        return Some(job);
    }
    let cap = need.max(64 << 10).next_power_of_two().min(READBACK_STAGING);
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).ok()?;
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).ok()?;
    list.Close().ok()?;
    let _ = list.SetName(windows::core::w!("ucl sparse readback list"));
    let buf = create_internal_committed_buffer(
        dev,
        D3D12_HEAP_TYPE_READBACK,
        cap as u64,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )
    .ok()?;
    let mut p: *mut c_void = std::ptr::null_mut();
    buf.Map(0, None, Some(&mut p)).ok()?;
    Some(RbJob { alloc, list, buf, ptr: p as *mut u8, cap, rb_v: 0, done_v: 0, copies: Vec::new(), ty, fences: None, seq: 0, ran_link_epoch: 0 })
}

/// Whether `rq` holds at least one finished unpopped `ImmJob` or `RbJob`.
unsafe fn rq_has_unpopped_finished(rq: &ReadbackQueue) -> bool {
    if rq.imm_jobs.iter().any(|j| super::super::real::fence_completed(&j.fence) >= j.value) {
        return true;
    }
    rq.rb_jobs.iter().any(|j| {
        let done_f = match (&j.fences, &rq.rbq_done) {
            (Some((_, b)), _) => b,
            (None, Some(d)) => d,
            (None, None) => return false,
        };
        super::super::real::fence_completed(done_f) >= j.done_v
    })
}

/// Whether any finished unpopped readback job exists (used by the background thread so it skips
/// `STATE` whenever nothing is ready to land or another thread is already landing).
pub(super) unsafe fn has_unpopped_finished_jobs(rb: &SharedReadbacks) -> bool {
    let rq = rb.lock().unwrap();
    rq_has_unpopped_finished(&rq)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ReadyCheck {
    NothingReady,
    LandNow,
    TimedOut,
}

/// Wait outside `STATE` and outside `READBACKS` for any already-prepared `prepare_after_execute`
/// plan (`rq.submitting > 0`) to publish or cancel within `deadline`, and then for any
/// `Drain::TitleDone` readback job whose title lists are already done on the GPU (up to `spin_us`
/// total across all such jobs).
///
/// Returns `ReadyCheck::LandNow` iff at least one job is finished or currently being landed under
/// `STATE` (meaning the caller must acquire `STATE` to land or synchronize with an in-flight land),
/// `ReadyCheck::TimedOut` if `deadline` expired while a submission was still publishing, or
/// `ReadyCheck::NothingReady` if no work is ready to land.
pub(super) unsafe fn wait_and_check_ready(rb: &SharedReadbacks, how: Drain, spin_us: u128, deadline: Option<std::time::Instant>) -> ReadyCheck {
    {
        let mut rq = rb.lock().unwrap();
        while rq.submitting > 0 {
            if let Some(dl) = deadline {
                let Some(rem) = dl.checked_duration_since(std::time::Instant::now()) else {
                    return ReadyCheck::TimedOut;
                };
                if rem.is_zero() {
                    return ReadyCheck::TimedOut;
                }
                let (g, res) = rb.published.wait_timeout(rq, rem).unwrap();
                rq = g;
                if rq.submitting > 0 && res.timed_out() {
                    return ReadyCheck::TimedOut;
                }
            } else {
                rq = rb.published.wait(rq).unwrap();
            }
        }
    }
    if how == Drain::TitleDone && spin_us > 0 {
        let to_wait: Vec<(ID3D12Fence, u64)> = {
            let rq = rb.lock().unwrap();
            let mut out = Vec::new();
            for j in &rq.rb_jobs {
                let (title_f, done_f, rb_v, done_v) = match (&j.fences, &rq.rbq_done) {
                    (Some((a, b)), _) => (a, b, j.rb_v, j.done_v),
                    (None, Some(d)) => (&rq.rb_fence, d, j.rb_v, j.done_v),
                    (None, None) => continue,
                };
                if super::super::real::fence_completed(done_f) < done_v && super::super::real::fence_completed(title_f) >= rb_v {
                    out.push((done_f.clone(), done_v));
                }
            }
            out
        };
        if !to_wait.is_empty() {
            // Single total spin budget across all title-done copies, completely outside all locks.
            let t0 = std::time::Instant::now();
            let mut timed_out = 0u64;
            for (done_f, done_v) in &to_wait {
                while super::super::real::fence_completed(done_f) < *done_v && t0.elapsed().as_micros() < spin_us {
                    std::thread::yield_now();
                }
                if super::super::real::fence_completed(done_f) < *done_v {
                    timed_out += 1;
                }
            }
            if timed_out > 0 {
                static LATE: AtomicU64 = AtomicU64::new(0);
                let prev = LATE.fetch_add(timed_out, Ordering::Relaxed);
                for n in 1..=timed_out {
                    let k = prev + n;
                    if k.is_power_of_two() {
                        crate::xlog_warn!("sparse: {k} copies back so far not finished after the title's work they follow – left for later");
                    }
                }
            }
        }
    }
    let rq = rb.lock().unwrap();
    if rq.landing > 0 || rq_has_unpopped_finished(&rq) {
        ReadyCheck::LandNow
    } else {
        ReadyCheck::NothingReady
    }
}

/// Record and submit async readback copies + fences on `queue` under `plan.rb_submit` (outside
/// `STATE`), then push the resulting `ImmJob` and `RbJob`s to `plan.readbacks` once both fences
/// have been signalled on `queue`.
pub(super) unsafe fn submit_async_readback(queue: &ID3D12CommandQueue, plan: AsyncReadbackPlan) {
    submit_async_readback_inner(
        queue,
        plan,
        #[cfg(test)]
        None,
    );
}

#[cfg(test)]
pub(super) type PublishHook<'a> = &'a dyn Fn(&ID3D12Fence, u64);

pub(super) unsafe fn submit_async_readback_inner(
    queue: &ID3D12CommandQueue,
    plan: AsyncReadbackPlan,
    #[cfg(test)] before_publish: Option<PublishHook<'_>>,
) {
    let AsyncReadbackPlan {
        rb_submit,
        readbacks,
        windows,
        batches,
        imm,
        notes,
        ran_behind,
        ran_link_epoch,
        write_tiles,
        extra_write_tiles,
        submitting,
    } = plan;
    // Lock order: the queue's submit lease (`queue_submit::with`) first, then `rb_submit`. The
    // signals and executes below take the lease again (`real::native_queue_signal`, `pc_execute`),
    // which is re-entrant only for a thread that already holds it: every caller of
    // `readback_after_execute` must run inside `queue`'s lease (list_x's submit effects and
    // kickoff do), or one thread holds `rb_submit` waiting for the lease while the lease holder
    // waits for `rb_submit`.
    let mut sub = rb_submit.lock().unwrap();
    // on this queue: [the title's lists] Signal(first, v) [the copies] Signal(second, v)
    let key = queue.as_raw() as usize;
    if !sub.rb_queue_fences.contains_key(&key) {
        let (Ok(a), Ok(b)) = (sub.dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE), sub.dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)) else {
            if !notes.is_empty() {
                crate::xlog_warn!(
                    "sparse: async readback CreateFence failed – sending {} page-view write notice(s) immediately",
                    notes.len()
                );
                for &(_, c_va, len) in &notes {
                    super::super::title_textures::gpu_wrote(c_va, len);
                }
            }
            submitting.abort_untracked(&write_tiles, ran_link_epoch);
            return;
        };
        sub.rb_queue_fences.insert(key, (a, b, 0));
    }
    let (fences, v) = {
        let e = sub.rb_queue_fences.get_mut(&key).expect("fences");
        e.2 += 1;
        ((e.0.clone(), e.1.clone()), e.2)
    };
    let _ = super::super::real::native_queue_signal(queue, &fences.0, v);

    let mut extra_write_tiles = extra_write_tiles;
    let mut extra_dirty = false;
    let mut submitted: Vec<RbJob> = Vec::with_capacity(batches.len());
    if !batches.is_empty() {
        let ty = queue.GetDesc().Type;
        let mut batch_iter = batches.into_iter();
        while let Some(batch) = batch_iter.next() {
            let need = batch.iter().map(|c| c.len).sum::<usize>();
            let Some(mut job) = take_or_alloc_rb_job(&sub.dev, &readbacks, need, ty) else {
                crate::xlog_warn!("sparse: no readback buffer for a copy back of {need} bytes – left out");
                for c in &batch {
                    extra_write_tiles.push(c.va & !(TILE - 1));
                }
                for rest in batch_iter {
                    for c in &rest {
                        extra_write_tiles.push(c.va & !(TILE - 1));
                    }
                }
                extra_dirty = true;
                // (the Signal after the loop still goes out: what was recorded for it stands)
                break;
            };
            let _ = job.alloc.Reset();
            let _ = super::super::submit_markers::reset_ucl_list(&sub.dev, &job.list, &job.alloc, "sparse-imm-rb");
            let mut off = 0usize;
            let mut ci = 0usize;
            while ci < batch.len() {
                let first = batch[ci];
                let first_off = off;
                let mut run_len = first.len;
                job.copies.push((first.va, off, first.len, first.gen, first.gpu_written));
                off += first.len;
                let mut cj = ci + 1;
                while cj < batch.len() && batch[cj].win == first.win && batch[cj].va == first.va + run_len {
                    let c = batch[cj];
                    job.copies.push((c.va, off, c.len, c.gen, c.gpu_written));
                    run_len += c.len;
                    off += c.len;
                    cj += 1;
                }
                let (base, ref res) = windows[first.win];
                job.list.CopyBufferRegion(&job.buf, first_off as u64, res, (first.va - base) as u64, run_len as u64);
                ci = cj;
            }
            // (the PC slot in the queue's ordered turn, `real::native_queue_execute`)
            #[cfg(test)]
            let fail_close = tests::take_fail_rb_close();
            #[cfg(not(test))]
            let fail_close = false;
            let executed = super::super::submit_markers::close_ucl_list(&job.list, super::super::submit_markers::OpKind::Copy).is_ok()
                && !fail_close
                && match job.list.cast::<ID3D12CommandList>() {
                    Ok(list) => {
                        super::super::real::native_queue_execute(queue, &list);
                        true
                    }
                    Err(_) => false,
                };
            if !executed {
                // Do not publish copies whose command list never executed; stale staging bytes
                // would otherwise land in CPU memory once the fence passes. Keep their tiles
                // tracked on `ImmJob` until the title fence retires.
                for &(va, _, _, _, _) in &job.copies {
                    extra_write_tiles.push(va & !(TILE - 1));
                }
                extra_dirty = true;
                job.copies.clear();
            }
            job.rb_v = v;
            job.done_v = v;
            job.fences = Some(fences.clone());
            job.ran_link_epoch = ran_link_epoch;
            submitted.push(job);
        }
        let _ = super::super::real::native_queue_signal(queue, &fences.1, v);
    }
    if extra_dirty {
        extra_write_tiles.sort_unstable();
        extra_write_tiles.dedup();
    }

    #[cfg(test)]
    if let Some(hook) = before_publish {
        hook(&fences.0, v);
    }

    let mut rq = readbacks.lock().unwrap();
    let mut added = 0usize;
    if !imm.is_empty() || !notes.is_empty() || !extra_write_tiles.is_empty() {
        rq.job_seq += 1;
        let seq = rq.job_seq;
        rq.imm_jobs.push_back(ImmJob {
            seq,
            fence: fences.0.clone(),
            value: v,
            writes: imm,
            notes,
            ran_behind,
            ran_link_epoch,
            write_tiles: extra_write_tiles,
        });
        added += 1;
    }
    for mut job in submitted {
        rq.job_seq += 1;
        job.seq = rq.job_seq;
        rq.rb_jobs.push_back(job);
        added += 1;
    }
    submitting.finish(&mut rq, added);
    if added > 0 {
        RB_ASYNC.store(true, Ordering::Relaxed);
    }
    drop(rq);
    readbacks.published.notify_all();
}

pub(super) unsafe fn readback_after_execute_with(state_lock: &Mutex<Option<State>>, queue: &ID3D12CommandQueue, ranges: &[(usize, usize)], imms: &[(usize, u64, u8)]) {
    let is_global = std::ptr::eq(state_lock, &STATE);
    let shader_ranges = if is_global && land_shader_copies_enabled() {
        shader_writes_asked()
    } else {
        Vec::new()
    };
    if ranges.is_empty() && imms.is_empty() && shader_ranges.is_empty() {
        return;
    }
    // Read `RAN_BEHIND` before locking `STATE` (leaf lock). Callers hold `queue`'s submit lease
    // across `ExecuteCommandLists` and `readback_after_execute`, so no concurrent wait on `queue`
    // can advance `RAN_BEHIND` in between.
    let ran_behind_entry = ran_behind_for(queue.as_raw() as usize);
    // Fast path: when `s.rbq.is_some()`, `prepare_after_execute` always takes the async path and
    // never touches the upload ring, slots, or `s.queue`, so it only takes `STATE` and never
    // contends on `UPLOAD_GATE`. When `s.rbq.is_none()`, drop `STATE` and re-acquire in strict
    // `UPLOAD_GATE -> STATE` order (never gating on transient `is_queue_held`, which can flip to
    // `false` concurrently on `ucl-defer-flush`).
    let mut need_sync_gate = false;
    let (mut plan, mut excess) = {
        let t0 = (is_global && super::super::write_watch_stats::deep()).then(std::time::Instant::now);
        let mut g = if is_global { lock_for_submit() } else { state_lock.lock().unwrap() };
        let _held = is_global.then(|| holding(Holder::After));
        if let Some(t0) = t0 {
            HELD.add(HELD_AFTER_WAIT, t0.elapsed().as_micros() as u64);
        }
        let Some(s) = g.as_mut() else { return };
        if is_global && s.rbq.is_none() {
            need_sync_gate = true;
            (None, Vec::new())
        } else {
            let (ran_behind, ran_link_epoch) = ran_behind_entry
                .filter(|&(gen, _, _)| gen == s.generation)
                .map_or((0, 0), |(_, v, epoch)| (v, epoch));
            s.prepare_after_execute_with_shader_copies(queue, ranges, imms, &shader_ranges, ran_behind, ran_link_epoch)
        }
    };
    if need_sync_gate {
        let measure = super::super::memory_report::enabled();
        let (mut uploads, timing) = UploadGateTiming::acquire(measure);
        let (sync_plan, sync_excess) = {
            let t0 = super::super::write_watch_stats::deep().then(std::time::Instant::now);
            let mut g = lock_for_submit();
            let _held = holding(Holder::After);
            if let Some(t0) = t0 {
                HELD.add(HELD_AFTER_WAIT, t0.elapsed().as_micros() as u64);
            }
            if let Some(s) = g.as_mut() {
                let (ran_behind, ran_link_epoch) = ran_behind_entry
                    .filter(|&(gen, _, _)| gen == s.generation)
                    .map_or((0, 0), |(_, v, epoch)| (v, epoch));
                s.prepare_after_execute_with_shader_copies(queue, ranges, imms, &shader_ranges, ran_behind, ran_link_epoch)
            } else {
                (None, Vec::new())
            }
        };
        let times = timing.finish();
        drop(uploads.take());
        if measure {
            note_readback_gate(times);
        }
        plan = sync_plan;
        excess = sync_excess;
    }
    drop(excess);
    if let Some(plan) = plan {
        submit_async_readback(queue, plan);
        if is_global {
            start_readback_thread();
        }
    }
}

/// Snapshot sparse writes and immediates after `queue`'s command lists have been submitted.
/// Each caller of `readback_after_execute` must be in the same `queue_submit::with` lease hold as
/// its `ExecuteCommandLists`, so `RAN_BEHIND[queue]` reflects the exact sparse fence value those
/// lists ran behind.
pub unsafe fn readback_after_execute(queue: &ID3D12CommandQueue, ranges: &[(usize, usize)], imms: &[(usize, u64, u8)]) {
    readback_after_execute_with(&STATE, queue, ranges, imms);
}

/// Run `validate` strictly inside `queue`'s `queue_submit::with` turn right before native
/// `ExecuteCommandLists`; skips execution and returns `Err(err)` when validation fails closed.
unsafe fn pc_execute_validated<E>(
    queue: &ID3D12CommandQueue,
    list: &ID3D12GraphicsCommandList,
    validate: impl FnOnce() -> Result<(), E>,
) -> Result<(), E> {
    type ExecFn = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
    const SLOT: usize = 10;
    let q = queue.as_raw();
    let f: ExecFn = if super::super::real::is_adopted(q) {
        std::mem::transmute(super::super::real::orig_fn(q, SLOT))
    } else {
        std::mem::transmute(*(*(q as *const *const usize)).add(SLOT))
    };
    let one = [list.as_raw()];
    // (main's ordered queue turn: re-entrant, so a caller already in it keeps it)
    super::super::queue_submit::with(q as usize, || {
        validate()?;
        super::super::deferred_queue::submit_execute_raw(q, &one, || {
            super::super::submit_stalls::timed(super::super::submit_stalls::Kind::Copies, || f(q, 1, one.as_ptr()));
        });
        Ok(())
    })
}

/// The PC `ExecuteCommandLists` of `queue` for `list` (an adopted title queue's own method,
/// not UCL's hook: this is not a submit of the title's).
pub(in crate::hle::d3d12x) unsafe fn pc_execute(queue: &ID3D12CommandQueue, list: &ID3D12GraphicsCommandList) {
    let _ = pc_execute_validated(queue, list, || Ok::<(), ()>(()));
}

/// copies back submitted and not landed yet, and whether any ran on the readback queue
pub(super) static RB_PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static RB_ASYNC: AtomicBool = AtomicBool::new(false);

/// Whether copies back land asynchronously (any ran on the readback queue so far)
pub fn readbacks_async() -> bool {
    RB_ASYNC.load(Ordering::Relaxed)
}

pub(super) unsafe fn settle_readbacks_with(state_lock: &Mutex<Option<State>>, rb: &Arc<SharedReadbacks>, how: Drain, spin_us: u128, lock_ms: Option<u64>) -> bool {
    let deadline = lock_ms.map(|ms| std::time::Instant::now() + std::time::Duration::from_millis(ms));
    match wait_and_check_ready(rb, how, spin_us, deadline) {
        ReadyCheck::NothingReady => return true,
        ReadyCheck::TimedOut => return false,
        ReadyCheck::LandNow => {}
    }
    let is_global = std::ptr::eq(state_lock, &STATE);
    let excess = match deadline {
        None => {
            let mut g = state_lock.lock().unwrap();
            let _held = is_global.then(|| holding(Holder::Settle));
            if let Some(s) = g.as_mut().filter(|s| Arc::ptr_eq(&s.readbacks, rb)) {
                s.land_finished_readbacks()
            } else {
                Vec::new()
            }
        }
        Some(dl) => {
            let rem = dl.saturating_duration_since(std::time::Instant::now());
            let Some(mut g) = try_lock_giving_way(state_lock, &SUBMITS_WAITING, rem, is_global && submit_lock_first()) else {
                return false;
            };
            let _held = is_global.then(|| holding(Holder::Settle));
            if let Some(s) = g.as_mut().filter(|s| Arc::ptr_eq(&s.readbacks, rb)) {
                s.land_finished_readbacks()
            } else {
                Vec::new()
            }
        }
    };
    drop(excess);
    true
}

/// Copies back that are done on the GPU, into the title's memory, and those whose title work
/// is done (waiting for the copy): before a CPU read of memory the title's lists wrote.
pub unsafe fn settle_readbacks() {
    if RB_PENDING.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(rb) = readbacks_arc() else { return };
    let _ = settle_readbacks_with(&STATE, &rb, Drain::TitleDone, 2000, None);
}

/// `settle_readbacks` from a fence observation: the state's lock is only tried (for ~5 ms), as
/// UCL may be waiting on a fence of its own with the lock held.
pub unsafe fn settle_readbacks_try() {
    settle_readbacks_within(5);
}

/// `settle_readbacks` with the state's lock waited for `ms` ms at most (false: it was not had:
/// what is pending stays pending). A copy back whose title work is done is waited for 0.3 ms
/// outside all locks; if no job finished yet, `STATE` is not locked at all.
pub unsafe fn settle_readbacks_within(ms: u64) -> bool {
    if RB_PENDING.load(Ordering::Acquire) == 0 {
        return true;
    }
    // (`UCL_LOOK_STATS=2`: the time a title's thread spends here when it looks at a fence)
    let _cost = super::super::write_watch_stats::deep().then(|| crate::hle::api_cost::time(crate::hle::api_cost::Call::FenceSettle));
    let Some(rb) = readbacks_arc() else { return true };
    settle_readbacks_with(&STATE, &rb, Drain::TitleDone, 300, Some(ms))
}

/// The thread that moves finished copies back into the title's memory, so it sees what its
/// lists wrote without submitting again (started with the first copy back).
pub(super) fn start_readback_thread() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("ucl-sparse-readback".into()).spawn(|| {
            crate::hle::thread_priority::boost_xcl_frame_thread("ucl-sparse-readback");
            loop {
                std::thread::sleep(std::time::Duration::from_micros(500));
                if RB_PENDING.load(Ordering::Acquire) == 0 {
                    continue;
                }
                // (`UCL_SUBMIT_LOCK_FIRST=1`: a submit waits for the lock: not now)
                if submit_lock_first() && SUBMITS_WAITING.load(Ordering::Acquire) > 0 {
                    continue;
                }
                let Some(rb) = readbacks_arc() else { continue };
                if unsafe { !has_unpopped_finished_jobs(&rb) } {
                    continue;
                }
                if submit_lock_first() && SUBMITS_WAITING.load(Ordering::Acquire) > 0 {
                    continue;
                }
                let excess = {
                    if let Ok(mut g) = STATE.try_lock() {
                        let _held = holding(Holder::ReadbackThread);
                        if let Some(s) = g.as_mut().filter(|s| Arc::ptr_eq(&s.readbacks, &rb)) {
                            unsafe { s.land_finished_readbacks() }
                        } else {
                            Vec::new()
                        }
                    } else {
                        Vec::new()
                    }
                };
                drop(excess);
            }
        });
    });
}

impl State {
    /// Snapshot mapped tiles and immediates under `&mut self` (`STATE`) for async readback, or
    /// execute the rare synchronous `rbq.is_none()` fallback inline.
    pub(super) unsafe fn prepare_after_execute(
        &mut self,
        queue: &ID3D12CommandQueue,
        ranges: &[(usize, usize)],
        imms: &[(usize, u64, u8)],
        ran_behind: u64,
        ran_link_epoch: u64,
    ) -> (Option<AsyncReadbackPlan>, Vec<RbJob>) {
        self.prepare_after_execute_with_shader_copies(queue, ranges, imms, &[], ran_behind, ran_link_epoch)
    }

    pub(super) unsafe fn prepare_after_execute_with_shader_copies(
        &mut self,
        queue: &ID3D12CommandQueue,
        ranges: &[(usize, usize)],
        imms: &[(usize, u64, u8)],
        shader_ranges: &[(usize, usize)],
        ran_behind: u64,
        ran_link_epoch: u64,
    ) -> (Option<AsyncReadbackPlan>, Vec<RbJob>) {
        let s = self;
        let mut last_wi: Option<usize> = None;
        let mut filtered: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
        for &(a, n) in ranges {
            if n > 0 && s.window_index_cached(a, &mut last_wi).is_some() {
                filtered.push((a, n));
            }
        }
        let merge_ranges = |raw: &mut Vec<(usize, usize)>| -> Vec<(usize, usize)> {
            raw.sort_unstable();
            let mut out: Vec<(usize, usize)> = Vec::with_capacity(raw.len());
            for &(a, n) in raw.iter() {
                match out.last_mut() {
                    Some(last) if a <= last.0.saturating_add(last.1) => {
                        let end = last.0.saturating_add(last.1).max(a.saturating_add(n));
                        last.1 = end - last.0;
                    }
                    _ => out.push((a, n)),
                }
            }
            out
        };
        let mut merged = merge_ranges(&mut filtered);
        // Immediates are stored by UCL when the lists are done. One that another write of these
        // lists overlaps comes back with the copy when that copy actually runs, and falls back to
        // `imm` if the copy is skipped (no entry, LAZY, or `ran_behind < not_before`). Without an
        // async readback queue, all immediates go through the synchronous copy path.
        let mut pending_imm: Vec<(bool, usize, u64, u8)> = Vec::new();
        let mut imm_ranges: Vec<(usize, usize)> = Vec::new();
        let mut has_overlap_imm = false;
        let queue_held = super::super::deferred_queue::is_queue_held(queue.as_raw() as usize);
        let use_async_rb = s.rbq.is_some() || queue_held;
        for &(a, v, n) in imms {
            let len = (n & 0x7f) as usize;
            if len == 0 || s.window_index_cached(a, &mut last_wi).is_none() {
                continue;
            }
            if !use_async_rb {
                imm_ranges.push((a, len));
            } else {
                let k = merged.partition_point(|&(ra, rn)| ra.saturating_add(rn) <= a);
                if merged.get(k).is_some_and(|&(ra, _)| ra < a.saturating_add(len)) {
                    imm_ranges.push((a, len));
                    pending_imm.push((true, a, v, n));
                    has_overlap_imm = true;
                } else {
                    pending_imm.push((false, a, v, n));
                }
            }
        }
        if !imm_ranges.is_empty() {
            merged.extend(imm_ranges);
            merged = merge_ranges(&mut merged);
        }
        let shader_only: Vec<(usize, usize)> = if shader_ranges.is_empty() {
            Vec::new()
        } else {
            let mut shader_filtered: Vec<(usize, usize)> = Vec::with_capacity(shader_ranges.len());
            for &(a, n) in shader_ranges {
                if n > 0 && s.window_index_cached(a, &mut last_wi).is_some() {
                    shader_filtered.push((a, n));
                }
            }
            let shader_merged = merge_ranges(&mut shader_filtered);
            subtract_sorted_ranges(&shader_merged, &merged)
        };
        if merged.is_empty() && pending_imm.is_empty() && shader_only.is_empty() {
            return (None, Vec::new());
        }
        // Collect page-view write notices BEFORE deciding pool-tile copies (independently of
        // `mapped` or `ran_behind < not_before`), so a submit that wrote into a view later
        // replaced by a pool tile still notifies `title_textures::gpu_wrote` after `fences.0`.
        let notes = s.collect_view_write_notes(&merged, ran_behind);
        if use_async_rb {
            let mut windows: Vec<(usize, ID3D12Resource)> = Vec::new();
            let mut win_slot_inline = [usize::MAX; 16];
            let mut win_slot_heap: Vec<usize> = if s.windows.len() > win_slot_inline.len() {
                vec![usize::MAX; s.windows.len()]
            } else {
                Vec::new()
            };
            let win_slot: &mut [usize] = if win_slot_heap.is_empty() {
                &mut win_slot_inline[..s.windows.len()]
            } else {
                &mut win_slot_heap[..]
            };
            let mut batches: Vec<Vec<RbChunk>> = Vec::new();
            let mut copied_tiles: FxHashSet<usize> = FxHashSet::default();
            let mut used = 0usize;
            for &(a, n) in &merged {
                let mut at = 0usize;
                while at < n {
                    let cur = a + at;
                    let tile = cur & !(TILE - 1);
                    let Some(wi) = s.window_index_cached(cur, &mut last_wi) else { break };
                    let to_tile_end = (tile + TILE) - cur;
                    // (a tile with no video memory has nothing to copy back, like one not mapped)
                    let Some((gen, not_before, is_view)) = s.mapped.get(&tile).filter(|e| e.pool != LAZY).map(|e| (e.gen, e.not_before, e.src != 0)) else {
                        at += (n - at).min(to_tile_end);
                        continue;
                    };
                    if ran_behind < not_before {
                        if is_view {
                            s.counts.early_copy_view += 1;
                        } else {
                            s.counts.early_copy_own += 1;
                        }
                        at += (n - at).min(to_tile_end);
                        continue;
                    }
                    if batches.is_empty() || used == READBACK_STAGING {
                        batches.push(Vec::new());
                        used = 0;
                    }
                    let lwi = if win_slot[wi] != usize::MAX {
                        win_slot[wi]
                    } else {
                        let idx = windows.len();
                        windows.push((s.windows[wi].0, s.windows[wi].1.clone()));
                        win_slot[wi] = idx;
                        idx
                    };
                    let win_len = s.window_sizes.get(wi).copied().unwrap_or(crate::gpu::uma::WINDOW);
                    let to_win_end = (s.windows[wi].0 + win_len) - cur;
                    let chunk = (n - at).min(READBACK_STAGING - used).min(to_tile_end).min(to_win_end);
                    batches.last_mut().expect("batch").push(RbChunk { win: lwi, va: cur, len: chunk, gen, gpu_written: true });
                    if has_overlap_imm {
                        copied_tiles.insert(tile);
                    }
                    used += chunk;
                    at += chunk;
                }
            }
            // Opt-in `UCL_LAND_SHADER_COPIES=1`: read back shader-written pool copies (`mapped`,
            // `e.src != 0`) with `gpu_written = false` so changed 64 B CPU chunks stay intact and
            // page-view tiles are never read back.
            for &(a, n) in &shader_only {
                let mut at = 0usize;
                while at < n {
                    let cur = a + at;
                    let tile = cur & !(TILE - 1);
                    let Some(wi) = s.window_index_cached(cur, &mut last_wi) else { break };
                    let to_tile_end = (tile + TILE) - cur;
                    let Some((gen, not_before)) = s
                        .mapped
                        .get(&tile)
                        .filter(|e| e.pool != LAZY && e.src != 0)
                        .map(|e| (e.gen, e.not_before))
                    else {
                        at += (n - at).min(to_tile_end);
                        continue;
                    };
                    if ran_behind < not_before {
                        s.counts.early_copy_view += 1;
                        at += (n - at).min(to_tile_end);
                        continue;
                    }
                    if batches.is_empty() || used == READBACK_STAGING {
                        batches.push(Vec::new());
                        used = 0;
                    }
                    let lwi = if win_slot[wi] != usize::MAX {
                        win_slot[wi]
                    } else {
                        let idx = windows.len();
                        windows.push((s.windows[wi].0, s.windows[wi].1.clone()));
                        win_slot[wi] = idx;
                        idx
                    };
                    let win_len = s.window_sizes.get(wi).copied().unwrap_or(crate::gpu::uma::WINDOW);
                    let to_win_end = (s.windows[wi].0 + win_len) - cur;
                    let chunk = (n - at).min(READBACK_STAGING - used).min(to_tile_end).min(to_win_end);
                    batches.last_mut().expect("batch").push(RbChunk { win: lwi, va: cur, len: chunk, gen, gpu_written: false });
                    used += chunk;
                    at += chunk;
                }
            }
            // Resolve immediates after the copy decisions; `not_before` never suppresses `imm`,
            // while a relink or whole-tile source decommit after this submit's `ran_link_epoch`
            // drops it.
            let mut imm: Vec<(usize, u64, u8, u32, usize, bool, u64)> = Vec::with_capacity(pending_imm.len());
            for (overlaps, a, v, n) in pending_imm {
                if overlaps {
                    let len = (n & 0x7f) as usize;
                    let last = a + len - 1;
                    let covered = ((a & !(TILE - 1))..=(last & !(TILE - 1)))
                        .step_by(TILE)
                        .all(|tile| copied_tiles.contains(&tile));
                    if covered {
                        continue;
                    }
                }
                let tile = a & !(TILE - 1);
                let cur_epoch = s.mirror_link_epoch.get(&tile).copied().unwrap_or(0);
                if cur_epoch > ran_link_epoch {
                    s.note_dropped_imm(a, v);
                    continue;
                }
                let entry = s.mapped.get(&tile);
                let gen = entry.map_or(0, |e| e.gen);
                let link = s.mirror_src.get(&tile).copied().unwrap_or(0);
                let in_pool = entry.is_some_and(|e| e.pool != LAZY && ran_behind >= e.not_before);
                imm.push((a, v, n, gen, link, in_pool, cur_epoch));
            }
            let write_tiles = if s.page_views.is_some() {
                s.window_tiles_for_sorted(&merged)
            } else {
                Vec::new()
            };
            let extra_write_tiles: Vec<usize> = if write_tiles.is_empty() {
                Vec::new()
            } else if notes.is_empty() && batches.is_empty() {
                write_tiles.clone()
            } else {
                let mut covered: FxHashSet<usize> = FxHashSet::default();
                for &(w_va, _, _) in &notes {
                    covered.insert(w_va & !(TILE - 1));
                }
                for batch in &batches {
                    for c in batch {
                        covered.insert(c.va & !(TILE - 1));
                    }
                }
                write_tiles
                    .iter()
                    .copied()
                    .filter(|w| !covered.contains(w))
                    .collect()
            };
            if imm.is_empty() && batches.is_empty() && notes.is_empty() && extra_write_tiles.is_empty() {
                return (None, Vec::new());
            }
            let submitting = SubmittingGuard::begin_with_writes(&s.readbacks, write_tiles.clone(), ran_link_epoch);
            return (
                Some(AsyncReadbackPlan {
                    rb_submit: Arc::clone(&s.rb_submit),
                    readbacks: Arc::clone(&s.readbacks),
                    windows,
                    batches,
                    imm,
                    notes,
                    ran_behind,
                    ran_link_epoch,
                    write_tiles,
                    extra_write_tiles,
                    submitting,
                }),
                Vec::new(),
            );
        }
        let mut shader_copy_sync: Vec<(usize, usize)> = Vec::new();
        for &(a, n) in &shader_only {
            let mut at = 0usize;
            while at < n {
                let cur = a + at;
                let tile = cur & !(TILE - 1);
                let to_tile_end = (tile + TILE) - cur;
                let chunk = (n - at).min(to_tile_end);
                if s.mapped.get(&tile).is_some_and(|e| e.pool != LAZY && e.src != 0 && ran_behind >= e.not_before) {
                    shader_copy_sync.push((cur, chunk));
                }
                at += chunk;
            }
        }
        let mut excess = Vec::new();
        if !merged.is_empty() || !shader_copy_sync.is_empty() {
            s.rb_value += 1;
            let v = s.rb_value;
            if super::super::real::native_queue_signal(queue, &s.rb_fence, v).is_ok() {
                let _ = super::super::real::native_queue_wait(&s.queue, &s.rb_fence, v);
                super::super::list_x::note_internal_wait(s.queue.as_raw() as usize, "sparse readback behind a title queue", &s.rb_fence, v);
            }
            if !merged.is_empty() {
                // (the ranges are the lists' own GPU writes)
                excess.extend(s.readback_ranges_with(&merged, true, Some(ran_behind)));
            }
            if !shader_copy_sync.is_empty() {
                excess.extend(s.readback_ranges_with(&shader_copy_sync, false, Some(ran_behind)));
            }
        }
        for &(_, c_va, len) in &notes {
            super::super::title_textures::gpu_wrote(c_va, len);
        }
        (None, excess)
    }

    /// `readback_after_execute` on a standalone `State` (tests only).
    #[cfg(test)]
    pub(super) unsafe fn after_execute(&mut self, queue: &ID3D12CommandQueue, ranges: &[(usize, usize)], imms: &[(usize, u64, u8)]) {
        self.after_execute_with_shader_copies(queue, ranges, imms, &[]);
    }

    /// `readback_after_execute` with explicit shader-write asks on a standalone `State` (tests only).
    #[cfg(test)]
    pub(super) unsafe fn after_execute_with_shader_copies(
        &mut self,
        queue: &ID3D12CommandQueue,
        ranges: &[(usize, usize)],
        imms: &[(usize, u64, u8)],
        shader_ranges: &[(usize, usize)],
    ) {
        let q = queue.as_raw() as usize;
        let ran_behind = self.waited.get(&q).copied().unwrap_or(0);
        let ran_link_epoch = self.waited_link_epoch.get(&q).copied().unwrap_or(0);
        let (plan, excess) = self.prepare_after_execute_with_shader_copies(queue, ranges, imms, shader_ranges, ran_behind, ran_link_epoch);
        drop(excess);
        if let Some(plan) = plan {
            submit_async_readback(queue, plan);
        }
    }
}

/// Synchronize `[va, va + len)` in a sparse window for a CPU read (`ID3D12Resource::Map` with
/// a non-empty read range, or `Map(0, NULL)` on a sparse readback resource): flushes pending
/// tile clears and unsubmitted CPU-changed chunks first so CPU writes are preserved, then
/// copies the range back from VRAM into CPU memory.
pub unsafe fn readback_now(va: usize, len: usize) {
    if len == 0 {
        return;
    }
    // (copies back already submitted land first, waited for outside all locks)
    if RB_PENDING.load(Ordering::Acquire) != 0 {
        if let Some(rb) = readbacks_arc() {
            wait_and_check_ready(&rb, Drain::TitleDone, 2000, None);
        }
    }
    let measure = super::super::memory_report::enabled();
    let _upload_lifetime = UPLOAD_STATE_LIFETIME.read().unwrap();
    let (mut uploads, mut timing) = UploadGateTiming::acquire(measure);
    let (excess, pending_prio) = readback_now_locked(va, len, &mut uploads, &mut timing);
    let times = timing.finish();
    drop(uploads.take());
    drop(_upload_lifetime);
    // (recycled copy-back jobs past the pool's cap drop outside all locks)
    drop(excess);
    apply_pending_priorities(pending_prio);
    if measure {
        note_readback_gate(times);
    }
}

/// `UCL_SPARSE_SYNC_READBACK_HOLD=1`: keep `STATE` and `UPLOAD_GATE` held across direct
/// `readback_now` GPU fence waits (opt-out switch for comparison/debugging).
fn sync_readback_hold() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_SPARSE_SYNC_READBACK_HOLD").is_ok_and(|v| v.trim() == "1"))
}

#[derive(Clone, Copy)]
struct DirectRbChunk {
    win: usize,
    win_base: usize,
    va: usize,
    off: usize,
    len: usize,
    gen: u32,
    pool: (u32, u32),
    sent_rev: u64,
}

fn recycle_rb_job(readbacks: &SharedReadbacks, mut job: RbJob, excess: &mut Vec<RbJob>) {
    job.copies.clear();
    let old_fences = job.fences.take();
    job.rb_v = 0;
    job.done_v = 0;
    job.seq = 0;
    job.ran_link_epoch = 0;
    {
        let mut rq = readbacks.lock().unwrap();
        if rq.rb_pool.len() < 32 {
            rq.rb_pool.push(job);
        } else {
            excess.push(job);
        }
    }
    drop(old_fences);
}

/// Append all sub-ranges of `[va, va + len)` (inside one 64 KiB tile) that do not overlap a
/// pending `to_zero` clear, so a bounded conflict fallback never reads back stale pre-clear VRAM.
pub(super) fn push_non_zero_pending_subranges(
    to_zero: &BTreeSet<(usize, usize)>,
    va: usize,
    len: usize,
    out: &mut Vec<(usize, usize)>,
) {
    let tile = va & !(TILE - 1);
    if to_zero.range((tile, 0)..(tile + TILE, 0)).next().is_none() {
        out.push((va, len));
        return;
    }
    let end = va + len;
    let mut at = va;
    while at < end {
        let pg = at & !(PAGE - 1);
        let step = (pg + PAGE).min(end) - at;
        let pending_zero = to_zero
            .range((tile, 0)..(tile + TILE, 0))
            .any(|&(za, zn)| za < at + step && at < za.saturating_add(zn));
        if !pending_zero {
            if let Some(last) = out.last_mut().filter(|last| last.0 + last.1 == at) {
                last.1 += step;
            } else {
                out.push((at, step));
            }
        }
        at += step;
    }
}

#[cfg(test)]
pub(super) type BeforeReadbackWaitHook<'a> = &'a dyn Fn(usize);

enum DirectRbAcquire {
    Job(RbJob),
    RetiredOverCap,
    AllocFailed,
}

/// Reap retired direct readback jobs, enforce `RETIRED_RB_CAP_BYTES`, and pop a pooled `RbJob` in
/// ONE single `readbacks` lock acquisition (falling back to unlocked D3D12 allocation only on pool
/// miss). Excess jobs are appended to `excess` and retired fences drop strictly outside all locks.
unsafe fn acquire_direct_rb_job(
    dev: &ID3D12Device,
    readbacks: &SharedReadbacks,
    need: usize,
    ty: D3D12_COMMAND_LIST_TYPE,
    excess: &mut Vec<RbJob>,
) -> DirectRbAcquire {
    enum PoolProbe {
        RetiredOverCap,
        Found(RbJob),
        Miss,
    }
    let (probe, reaped_excess, fences) = {
        let mut rq = readbacks.lock().unwrap();
        let (reaped_excess, fences) = rq.reap_retired_rb_jobs();
        if rq.retired_rb_bytes >= RETIRED_RB_CAP_BYTES {
            (PoolProbe::RetiredOverCap, reaped_excess, fences)
        } else {
            let found_idx = rq
                .rb_pool
                .iter()
                .enumerate()
                .filter(|(_, j)| j.cap >= need && j.ty == ty)
                .min_by_key(|(_, j)| j.cap)
                .map(|(i, _)| i);
            let probe = match found_idx {
                Some(i) => PoolProbe::Found(rq.rb_pool.swap_remove(i)),
                None => PoolProbe::Miss,
            };
            (probe, reaped_excess, fences)
        }
    };
    drop(fences);
    excess.extend(reaped_excess);
    match probe {
        PoolProbe::RetiredOverCap => return DirectRbAcquire::RetiredOverCap,
        PoolProbe::Found(job) => return DirectRbAcquire::Job(job),
        PoolProbe::Miss => {}
    }
    let cap = need.max(64 << 10).next_power_of_two().min(READBACK_STAGING);
    let Ok(alloc) = dev.CreateCommandAllocator::<ID3D12CommandAllocator>(ty) else {
        return DirectRbAcquire::AllocFailed;
    };
    let Ok(list) = dev.CreateCommandList::<_, _, ID3D12GraphicsCommandList>(0, ty, &alloc, None) else {
        return DirectRbAcquire::AllocFailed;
    };
    if list.Close().is_err() {
        return DirectRbAcquire::AllocFailed;
    }
    let _ = list.SetName(windows::core::w!("ucl sparse readback list"));
    let Some(buf) = create_internal_committed_buffer(
        dev,
        D3D12_HEAP_TYPE_READBACK,
        cap as u64,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )
    .ok()
    else {
        return DirectRbAcquire::AllocFailed;
    };
    let mut p: *mut c_void = std::ptr::null_mut();
    if buf.Map(0, None, Some(&mut p)).is_err() {
        return DirectRbAcquire::AllocFailed;
    }
    DirectRbAcquire::Job(RbJob {
        alloc,
        list,
        buf,
        ptr: p as *mut u8,
        cap,
        rb_v: 0,
        done_v: 0,
        copies: Vec::new(),
        ty,
        fences: None,
        seq: 0,
        ran_link_epoch: 0,
    })
}

/// Remove and coalesce only pending `to_zero` entries overlapping `[lo, hi)`, leaving unrelated
/// tile clears queued for the next title submit so `readback_now` does not stall behind them.
pub(super) fn take_overlapping_zeros(to_zero: &mut BTreeSet<(usize, usize)>, lo: usize, hi: usize) -> Vec<(usize, usize)> {
    if to_zero.is_empty() || lo >= hi {
        return Vec::new();
    }
    debug_assert!(
        to_zero
            .iter()
            .all(|&(za, zn)| zn > 0 && (za & !(TILE - 1)) == ((za.saturating_add(zn - 1)) & !(TILE - 1))),
        "to_zero entries must stay within one TILE"
    );
    let lo_tile = lo & !(TILE - 1);
    let mut hit: Vec<(usize, usize)> = Vec::new();
    if let Some(&(za, zn)) = to_zero.range(..(lo_tile, 0)).next_back() {
        if za < hi && za.saturating_add(zn) > lo {
            hit.push((za, zn));
        }
    }
    if let Some(hi_bound) = hi.checked_add(TILE - 1).map(|v| v & !(TILE - 1)).filter(|&b| b >= lo_tile) {
        for &(za, zn) in to_zero.range((lo_tile, 0)..(hi_bound, 0)) {
            if za < hi && za.saturating_add(zn) > lo {
                hit.push((za, zn));
            }
        }
    } else {
        for &(za, zn) in to_zero.range((lo_tile, 0)..) {
            if za < hi && za.saturating_add(zn) > lo {
                hit.push((za, zn));
            }
        }
    }
    if hit.is_empty() {
        return Vec::new();
    }
    for item in &hit {
        to_zero.remove(item);
    }
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(hit.len());
    for (a, n) in hit {
        match merged.last_mut() {
            Some(last) if a <= last.0.saturating_add(last.1) => {
                let end = last.0.saturating_add(last.1).max(a.saturating_add(n));
                last.1 = end - last.0;
            }
            _ => merged.push((a, n)),
        }
    }
    merged
}

/// `readback_now` with the upload gate held. Returns any excess recycled `RbJob`s and newly
/// allocated sparse pool heaps awaiting unlocked `SetResidencyPriority` for the caller to process
/// outside `STATE`, `UPLOAD_GATE`, and `UPLOAD_STATE_LIFETIME`.
pub(super) unsafe fn readback_now_locked(
    va: usize, len: usize, uploads: &mut Option<UploadGuard>, timing: &mut UploadGateTiming,
) -> (Vec<RbJob>, Option<(ID3D12Device, Vec<ID3D12Heap>)>) {
    readback_now_locked_on(
        &STATE,
        va,
        len,
        READBACK_STAGING,
        5000,
        uploads,
        timing,
        #[cfg(test)]
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn readback_now_locked_on(
    state_lock: &Mutex<Option<State>>,
    va: usize,
    len: usize,
    batch_cap: usize,
    wait_timeout_ms: u32,
    uploads: &mut Option<UploadGuard>,
    timing: &mut UploadGateTiming,
    #[cfg(test)] before_wait: Option<BeforeReadbackWaitHook<'_>>,
) -> (Vec<RbJob>, Option<(ID3D12Device, Vec<ID3D12Heap>)>) {
    let is_global = std::ptr::eq(state_lock, &STATE);
    let batch_cap = batch_cap.clamp(1, READBACK_STAGING);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    let mut cursor = va;
    let end = va.saturating_add(len);
    let mut excess: Vec<RbJob> = Vec::new();
    let mut reuse_guard = None;
    let mut dirty_runs: Vec<(usize, usize)> = Vec::new();
    let mut chunks: Vec<DirectRbChunk> = Vec::new();
    #[cfg(test)]
    let mut batch_idx = 0usize;
    'prepare: loop {
        if cursor >= end {
            return (excess, None);
        }
        let (mut g, held) = reuse_guard.take().unwrap_or_else(|| {
            let g = if is_global { lock_state() } else { state_lock.lock().unwrap() };
            let held = is_global.then(|| holding(Holder::CpuRead));
            (g, held)
        });
        let Some(s) = g.as_mut() else {
            return (excess, None);
        };
        let mut last_wi: Option<usize> = None;
        if s.window_index_cached(cursor, &mut last_wi).is_none() {
            let pending_prio = s.take_pending_priority_heaps();
            return (excess, pending_prio);
        }
        let sync_hold = sync_readback_hold();
        let batch_end = if sync_hold { end } else { cursor.saturating_add(batch_cap).min(end) };
        // Drain pending tile clears overlapping `[cursor, batch_end)` on every batch (including
        // batches after a released-lock GPU wait) so newly recommitted or reused pool tiles never
        // read back stale VRAM bytes, without stalling behind unrelated clears on other tiles.
        let zeroed = take_overlapping_zeros(&mut s.to_zero, cursor, batch_end);
        if !zeroed.is_empty() {
            for &(a, n) in &zeroed {
                s.clear_sent_range(a, n);
            }
            match s.upload_zeros(&zeroed) {
                UploadStep::Done(PreparationOutcome::Ready) => {}
                UploadStep::Wait(ticket) => {
                    // Publish the clear retry journal before another uploader can take the gate. It
                    // may consume it while this thread waits; after reacquiring, restart from state.
                    rejournal_zeros(&mut s.to_zero, zeroed);
                    drop(held);
                    drop(g);
                    if !timing.with_released(uploads, || wait_upload_released(ticket)) {
                        return (excess, None);
                    }
                    continue 'prepare;
                }
                UploadStep::Done(_) => {
                    rejournal_zeros(&mut s.to_zero, zeroed);
                    let pending_prio = s.take_pending_priority_heaps();
                    return (excess, pending_prio);
                }
            }
        }
        // Preserve any unsubmitted CPU writes on chunks overlapping `[cursor, batch_end)` (read at
        // the tile's CPU address: a mirrored tile shows another CPU view). Hoist `LAZY` read guard
        // and AVX2 dispatch outside the page loop, scan only overlapping 64-byte chunks on partial
        // pages, and engage parallel `scan_pages_with_scratch` for large (>= 512 KiB) ranges.
        dirty_runs.clear();
        if batch_end - cursor >= 128 * PAGE {
            let first_full = cursor.next_multiple_of(PAGE).min(batch_end);
            let last_full = (batch_end & !(PAGE - 1)).max(first_full);
            let mut pages = std::mem::take(&mut s.upload_scratch.pages);
            pages.clear();
            {
                let lazy_marks = crate::hle::kernelx::lazy::sparse_marks_if_any();
                if cursor < first_full {
                    let p = cursor & !(PAGE - 1);
                    let t = p & !(TILE - 1);
                    let idx = (p - t) / PAGE;
                    if let Some(entry) = s.mapped.get(&t).filter(|e| {
                        e.holes & (1u16 << idx) == 0 && !lazy_marks.as_ref().is_some_and(|m| m.is_marked(e.cpu(t)))
                    }) {
                        let bytes = std::slice::from_raw_parts((entry.cpu(t) + (p - t)) as *const u8, PAGE);
                        let chunk_lo = (cursor - p) / CHUNK;
                        let chunk_hi = (first_full - p).div_ceil(CHUNK).min(CHUNKS);
                        scan_page_chunks_fast(
                            bytes,
                            p,
                            &entry.sent[idx],
                            chunk_lo,
                            chunk_hi,
                            &mut dirty_runs,
                            #[cfg(target_arch = "x86_64")]
                            use_avx2,
                        );
                    }
                }
                let mut pg = first_full;
                while pg < last_full {
                    let t = pg & !(TILE - 1);
                    let tile_end = (t + TILE).min(last_full);
                    if let Some(entry) = s.mapped.get_mut(&t).filter(|e| !lazy_marks.as_ref().is_some_and(|m| m.is_marked(e.cpu(t)))) {
                        let cpu = entry.cpu(t);
                        let holes = entry.holes;
                        let sent_ptr = entry.sent.as_mut_ptr();
                        let mut p = pg;
                        while p < tile_end {
                            let idx = (p - t) / PAGE;
                            if holes & (1u16 << idx) == 0 {
                                pages.push(PageSlot { cpu: cpu + (p - t), win: p, slot: sent_ptr.add(idx) });
                            }
                            p += PAGE;
                        }
                    }
                    pg = tile_end;
                }
            }
            if !pages.is_empty() {
                let _ = scan_pages_with_scratch(&pages, &mut dirty_runs, &mut s.upload_scratch.scan_outs);
            }
            pages.clear();
            s.upload_scratch.pages = pages;
            if last_full < batch_end {
                let lazy_marks = crate::hle::kernelx::lazy::sparse_marks_if_any();
                let p = last_full;
                let t = p & !(TILE - 1);
                let idx = (p - t) / PAGE;
                if let Some(entry) = s.mapped.get(&t).filter(|e| {
                    e.holes & (1u16 << idx) == 0 && !lazy_marks.as_ref().is_some_and(|m| m.is_marked(e.cpu(t)))
                }) {
                    let bytes = std::slice::from_raw_parts((entry.cpu(t) + (p - t)) as *const u8, PAGE);
                    let chunk_hi = (batch_end - p).div_ceil(CHUNK).min(CHUNKS);
                    scan_page_chunks_fast(
                        bytes,
                        p,
                        &entry.sent[idx],
                        0,
                        chunk_hi,
                        &mut dirty_runs,
                        #[cfg(target_arch = "x86_64")]
                        use_avx2,
                    );
                }
            }
        } else {
            let lazy_marks = crate::hle::kernelx::lazy::sparse_marks_if_any();
            let mut pg = cursor & !(PAGE - 1);
            while pg < batch_end {
                let t = pg & !(TILE - 1);
                let tile_end = (t + TILE).min(batch_end);
                if let Some(entry) = s.mapped.get(&t).filter(|e| !lazy_marks.as_ref().is_some_and(|m| m.is_marked(e.cpu(t)))) {
                    let cpu = entry.cpu(t);
                    let holes = entry.holes;
                    let mut p = pg;
                    while p < tile_end {
                        let idx = (p - t) / PAGE;
                        if holes & (1u16 << idx) == 0 {
                            let bytes = std::slice::from_raw_parts((cpu + (p - t)) as *const u8, PAGE);
                            let chunk_lo = cursor.saturating_sub(p) / CHUNK;
                            let chunk_hi = (batch_end.min(p + PAGE) - p).div_ceil(CHUNK).min(CHUNKS);
                            scan_page_chunks_fast(
                                bytes,
                                p,
                                &entry.sent[idx],
                                chunk_lo,
                                chunk_hi,
                                &mut dirty_runs,
                                #[cfg(target_arch = "x86_64")]
                                use_avx2,
                            );
                        }
                        p += PAGE;
                    }
                }
                pg = tile_end;
            }
        }
        if !dirty_runs.is_empty() {
            match s.upload_dirty(&dirty_runs) {
                UploadStep::Done(PreparationOutcome::Ready) => {}
                UploadStep::Wait(ticket) => {
                    // Dirty bytes were only observed, not removed from a journal. Another uploader
                    // may send them while this thread waits; restart and rescan current hashes.
                    let pending_prio = s.take_pending_priority_heaps();
                    drop(held);
                    drop(g);
                    if !timing.with_released(uploads, || {
                        apply_pending_priorities(pending_prio);
                        wait_upload_released(ticket)
                    }) {
                        return (excess, None);
                    }
                    continue 'prepare;
                }
                UploadStep::Done(_) => {
                    let pending_prio = s.take_pending_priority_heaps();
                    return (excess, pending_prio);
                }
            }
        }
        if sync_hold {
            // Opt-out path: keep STATE and UPLOAD_GATE held across synchronous copy-back.
            excess.extend(s.finish_readback_now(cursor, end - cursor));
            let pending_prio = s.take_pending_priority_heaps();
            return (excess, pending_prio);
        }
        // (the range is what the CPU reads, not what the GPU wrote: a changed chunk keeps its bytes;
        // notify any page views in this batch's range so `title_textures::KNOWN` observes direct GPU writes)
        s.notify_views_in_range(cursor, batch_end - cursor);
        s.flush_pending();
        if RB_PENDING.load(Ordering::Acquire) != 0 {
            excess.extend(s.land_finished_readbacks());
        }

        chunks.clear();
        let mut used = 0usize;
        let mut cur = cursor;
        while cur < batch_end && used < batch_cap {
            let tile = cur & !(TILE - 1);
            let Some(wi) = s.window_index_cached(cur, &mut last_wi) else {
                cur = end;
                break;
            };
            let b = s.windows[wi].0;
            let win_len = s.window_sizes.get(wi).copied().unwrap_or(crate::gpu::uma::WINDOW);
            let to_tile_end = (tile + TILE) - cur;
            let Some(entry) = s.mapped.get(&tile).filter(|e| e.pool != LAZY) else {
                cur = cur.saturating_add((batch_end - cur).min(to_tile_end));
                continue;
            };
            let to_win_end = (b + win_len) - cur;
            let chunk = (batch_end - cur).min(batch_cap - used).min(to_tile_end).min(to_win_end);
            chunks.push(DirectRbChunk {
                win: wi,
                win_base: b,
                va: cur,
                off: used,
                len: chunk,
                gen: entry.gen,
                pool: entry.pool,
                sent_rev: entry.sent_rev,
            });
            used += chunk;
            cur += chunk;
        }
        let next_cursor = cur;
        if chunks.is_empty() {
            cursor = next_cursor;
            if cursor < end {
                reuse_guard = Some((g, held));
                continue 'prepare;
            }
            let pending_prio = s.take_pending_priority_heaps();
            return (excess, pending_prio);
        }
        let fallback_len = next_cursor.min(batch_end) - cursor;
        // Reap any completed timed-out retired jobs, enforce `RETIRED_RB_CAP_BYTES`, and pop a
        // pooled `RbJob` in a single `readbacks` lock acquisition.
        let job = match acquire_direct_rb_job(&s.dev, &s.readbacks, used, D3D12_COMMAND_LIST_TYPE_DIRECT, &mut excess) {
            DirectRbAcquire::Job(job) => job,
            DirectRbAcquire::RetiredOverCap | DirectRbAcquire::AllocFailed => {
                excess.extend(s.readback_ranges(&[(cursor, fallback_len)], false));
                cursor = next_cursor;
                if cursor < end {
                    reuse_guard = Some((g, held));
                    continue 'prepare;
                }
                let pending_prio = s.take_pending_priority_heaps();
                return (excess, pending_prio);
            }
        };
        if job.alloc.Reset().is_err()
            || super::super::submit_markers::reset_ucl_list(&s.dev, &job.list, &job.alloc, "sparse-readback").is_err()
        {
            // Do not recycle a job whose allocator/list failed to reset; drop outside locks.
            excess.push(job);
            excess.extend(s.readback_ranges(&[(cursor, fallback_len)], false));
            cursor = next_cursor;
            if cursor < end {
                reuse_guard = Some((g, held));
                continue 'prepare;
            }
            let pending_prio = s.take_pending_priority_heaps();
            return (excess, pending_prio);
        }
        // Coalesce contiguous same-window chunks into single CopyBufferRegion commands while
        // keeping per-tile revision metadata in `chunks` for exact validation on land.
        let mut ci = 0usize;
        while ci < chunks.len() {
            let first = chunks[ci];
            let mut run_len = first.len;
            let mut cj = ci + 1;
            while cj < chunks.len()
                && chunks[cj].win == first.win
                && chunks[cj].va == first.va + run_len
                && chunks[cj].off == first.off + run_len
            {
                run_len += chunks[cj].len;
                cj += 1;
            }
            job.list.CopyBufferRegion(
                &job.buf,
                first.off as u64,
                &s.windows[first.win].1,
                (first.va - first.win_base) as u64,
                run_len as u64,
            );
            ci = cj;
        }
        let list = match super::super::submit_markers::close_ucl_list(&job.list, super::super::submit_markers::OpKind::Copy) {
            Ok(()) => job.list.cast::<ID3D12CommandList>().ok(),
            Err(_) => None,
        };
        let Some(list) = list else {
            // An unclosed recording list must never be recycled (future `alloc.Reset()` would
            // fail); drop it outside locks and finish this batch synchronously.
            excess.push(job);
            excess.extend(s.readback_ranges(&[(cursor, fallback_len)], false));
            cursor = next_cursor;
            if cursor < end {
                reuse_guard = Some((g, held));
                continue 'prepare;
            }
            let pending_prio = s.take_pending_priority_heaps();
            return (excess, pending_prio);
        };
        if super::super::sparse_submit_ring::on() {
            let mut tally = super::super::sparse_submit_ring::Tally::default();
            for c in &chunks {
                tally.copy(c.win_base, c.va, c.len);
            }
            s.note_list(super::super::sparse_submit_ring::Kind::Readback, super::super::sparse_submit_ring::NO_SLOT, &mut tally, s.value + 1);
        }
        super::super::title_textures::own_work(|| {
            super::super::real::native_queue_execute(&s.queue, &list);
        });
        if !s.signal() {
            // The command list was already submitted without a completion fence; never free or
            // recycle its allocator or staging buffer while the GPU may still access them.
            std::mem::forget(job);
            let pending_prio = s.take_pending_priority_heaps();
            return (excess, pending_prio);
        }
        let v_copy = s.value;
        let gen_state = s.generation;
        let fence = s.fence.clone();
        let dev = s.dev.clone();
        let readbacks = Arc::clone(&s.readbacks);
        let pending_prio = s.take_pending_priority_heaps();
        #[cfg(test)]
        let cur_batch = batch_idx;
        #[cfg(test)]
        {
            batch_idx += 1;
        }
        // Release both `STATE` and `UPLOAD_GATE` across the GPU fence wait. Because `s.value` was
        // already incremented after submitting our copy on `s.queue`, any concurrent submission
        // orders behind `v_copy`, and per-tile `(gen, pool, not_before, sent_rev)` checks prevent
        // ABA/clobbering on reacquire.
        drop(held);
        drop(g);
        let mut pending_event = None;
        let wait_res = timing.with_released(uploads, || {
            apply_pending_priorities(pending_prio);
            #[cfg(test)]
            if let Some(hook) = before_wait {
                hook(cur_batch);
            }
            wait_fence_tls(&fence, v_copy, &dev, wait_timeout_ms, &mut pending_event)
        });
        enum DirectWaitOutcome {
            Completed,
            TimedOut,
            Failed,
        }
        let outcome = match wait_res {
            Ok(()) => DirectWaitOutcome::Completed,
            Err(crate::gpu::fence::FenceError::Timeout(ms)) => {
                let done_v = super::super::real::fence_completed(&fence);
                if done_v == u64::MAX {
                    crate::xlog_warn!("sparse: direct readback fence {v_copy} observed device removal after {ms} ms");
                    DirectWaitOutcome::Failed
                } else if done_v >= v_copy {
                    DirectWaitOutcome::Completed
                } else {
                    crate::xlog_warn!(
                        "sparse: direct readback fence {v_copy} still pending after {ms} ms (at {done_v}) – retiring job for later reap"
                    );
                    DirectWaitOutcome::TimedOut
                }
            }
            Err(e) => {
                crate::xlog_warn!("sparse: direct readback fence {v_copy} failed: {e}");
                DirectWaitOutcome::Failed
            }
        };
        match outcome {
            DirectWaitOutcome::Completed => {}
            DirectWaitOutcome::TimedOut => {
                // `Signal(v_copy)` succeeded and the device is still alive: park `job` in
                // `retired_rb_jobs` so `reap_retired_rb_jobs` reclaims its staging buffer,
                // allocator, and list once `fence >= v_copy` without ever landing stale bytes.
                let old_fences = readbacks.lock().unwrap().push_retired_rb_job(
                    job, fence, v_copy, gen_state, pending_event,
                );
                drop(old_fences);
                return (excess, None);
            }
            DirectWaitOutcome::Failed => {
                // Device removed or fence wait failed: never free or recycle an unverified job.
                std::mem::forget(job);
                return (excess, None);
            }
        }
        let mut g = if is_global { lock_state() } else { state_lock.lock().unwrap() };
        let held = is_global.then(|| holding(Holder::CpuRead));
        let Some(s) = g.as_mut() else {
            recycle_rb_job(&readbacks, job, &mut excess);
            return (excess, None);
        };
        if s.generation != gen_state || s.fence.as_raw() != fence.as_raw() {
            recycle_rb_job(&readbacks, job, &mut excess);
            let pending_prio = s.take_pending_priority_heaps();
            return (excess, pending_prio);
        }
        s.reclaim_ring();
        let mut retry_ranges: Vec<(usize, usize)> = Vec::new();
        for c in &chunks {
            let tile = c.va & !(TILE - 1);
            let Some(entry) = s.mapped.get(&tile).filter(|e| e.pool != LAZY) else {
                continue;
            };
            if entry.gen != c.gen || entry.pool != c.pool || entry.not_before > v_copy {
                continue;
            }
            if entry.sent_rev != c.sent_rev {
                push_non_zero_pending_subranges(&s.to_zero, c.va, c.len, &mut retry_ranges);
                continue;
            }
            s.copy_back(job.ptr, c.va, c.off, c.len, c.gen, false);
        }
        recycle_rb_job(&s.readbacks, job, &mut excess);
        if !retry_ranges.is_empty() {
            excess.extend(s.readback_ranges(&retry_ranges, false));
        }
        cursor = next_cursor;
        if cursor < end {
            reuse_guard = Some((g, held));
            continue 'prepare;
        }
        let pending_prio = s.take_pending_priority_heaps();
        return (excess, pending_prio);
    }
}

/// Clears taken from `State::to_zero` that did not go out, back into it, a piece per tile (a
/// decommit removes the pieces of its tiles by their start: a run over several tiles would
/// outlive one of them).
pub(super) fn rejournal_zeros(to_zero: &mut BTreeSet<(usize, usize)>, runs: Vec<(usize, usize)>) {
    for (a, n) in runs {
        let end = a + n;
        let mut p = a;
        while p < end {
            let next = ((p & !(TILE - 1)) + TILE).min(end);
            to_zero.insert((p, next - p));
            p = next;
        }
    }
}

/// Drop all idle recycled `RbJob`s (readback staging buffers + command allocators/lists) from
/// `rb` strictly outside `ReadbackQueue` and without acquiring `STATE`. Reaps any finished
/// timed-out direct readback jobs first so their buffers are freed under memory pressure too.
/// Returns bytes freed.
pub(super) fn drain_rb_pool_in(rb: &SharedReadbacks) -> usize {
    let (drained, reaped_excess, reaped_fences): (Vec<RbJob>, Vec<RbJob>, Vec<ID3D12Fence>) = {
        let mut rq = rb.lock().unwrap();
        let (reaped_excess, reaped_fences) = unsafe { rq.reap_retired_rb_jobs() };
        (std::mem::take(&mut rq.rb_pool), reaped_excess, reaped_fences)
    };
    let bytes: usize = drained.iter().chain(&reaped_excess).map(|j| j.cap).sum();
    drop(reaped_fences);
    drop(reaped_excess);
    drop(drained);
    bytes
}

/// Drop all idle recycled async-readback jobs from the active sparse state without acquiring
/// `STATE` (`READBACKS` -> clone `Arc` -> unlock -> lock `SharedReadbacks` -> drain -> drop
/// COM handles strictly outside all locks). Returns bytes freed.
pub(in crate::hle::d3d12x) fn drain_rb_pool() -> usize {
    let Some(rb) = readbacks_arc() else { return 0 };
    drain_rb_pool_in(&rb)
}

/// Minimum interval between periodic background drains of `ReadbackQueue::rb_pool`.
const RB_POOL_TRIM_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(10);

static LAST_RB_POOL_TRIM: Mutex<Option<std::time::Instant>> = Mutex::new(None);

pub(super) fn should_trim_rb_pool(
    hard_total: bool,
    host_phys_low: bool,
    non_local_low: bool,
    dmem: super::super::governor::Level,
) -> bool {
    hard_total
        || host_phys_low
        || non_local_low
        || dmem >= super::super::governor::Level::Soft
}

/// Proactively drain idle `ReadbackQueue::rb_pool` staging buffers when combined OS residency is
/// under hard pressure, host available physical RAM drops below `HOST_PHYS_LOW_BYTES`, non-local
/// headroom is low, or the direct-memory governor reaches `Soft` or higher, subject to
/// `RB_POOL_TRIM_COOLDOWN`. Safe to call from any thread: never acquires `STATE` and drops COM
/// handles strictly outside `ReadbackQueue`.
pub(crate) fn trim_readback_pool_under_pressure() -> u64 {
    if !should_trim_rb_pool(
        super::super::vram::hard_total_pressure_active(),
        super::super::vram::host_phys_low(),
        super::super::vram::non_local_headroom_low(),
        super::super::governor::level(),
    ) {
        return 0;
    }
    let now = std::time::Instant::now();
    {
        let mut last = LAST_RB_POOL_TRIM.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|t| now.saturating_duration_since(t) < RB_POOL_TRIM_COOLDOWN) {
            return 0;
        }
        *last = Some(now);
    }
    let freed = drain_rb_pool() as u64;
    if freed > 0 {
        super::super::vram::record_hard_reclaim(false, 0, 0, 0, 0, freed);
    }
    freed
}

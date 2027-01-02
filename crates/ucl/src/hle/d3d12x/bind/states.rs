//! The bind state of each command list, found by the list, and the counts of draws and dispatches.
use super::*;

pub(super) const STATE_SHARDS: usize = 64;

pub(super) struct BindEntry {
    pub(super) live: AtomicBool,
    /// Whether shader UAV, UMA buffer, copy, clear-UAV, or indirect work may have executed on
    /// this command list since the last global UMA/UAV barrier (or reset/split). Defaults to
    /// `true` (fail-closed) so the first barrier on a fresh/reset/split list (which may
    /// synchronize against an earlier command list on the queue) is never elided.
    pub(super) uma_uav_dirty: AtomicBool,
    /// Whether `RENDER_TARGET`, `DEPTH_STENCIL`, `RESOLVE`, `DiscardResource`, or graphics draw
    /// work may have executed on this command list (or a prior command list on the same queue)
    /// since the last full RT/DS/Resolve global sync (or legacy `UAV(NULL)`). Defaults to `true`
    /// (fail-closed) on creation, reset, split, and lazy tracking so cross-CL RT/DS writes are
    /// never missed; the first promoted full global sync on the list clears it to `false`.
    pub(super) rt_ds_dirty: AtomicBool,
    /// Most recent enhanced/legacy global barrier emitted on this command list with ZERO
    /// intervening GPU work (cleared by `mark_uav_dirty`, `mark_rt_ds_dirty`, and
    /// `reset_uav_dirty`) so an immediately subsequent subsumed global barrier is elided.
    pub(super) last_global_valid: AtomicBool,
    /// True immediately after a legacy null `D3D12_RESOURCE_BARRIER_TYPE_UAV(NULL)` was emitted
    /// (`emit_uav_barrier_pc` / legacy fallback) with no full RT/DS/COPY/UMA sync yet: per D3D12
    /// spec, legacy `UAV(NULL)` ONLY orders `UNORDERED_ACCESS`, so follow-up `#146` `COPY` and
    /// `RT -> SRV` enhanced barriers must NEVER be clean-elided.
    pub(super) legacy_uav_only: AtomicBool,
    /// True after UAV/compute/draw/copy work may have promoted a `COMMON` UMA window buffer into
    /// `UNORDERED_ACCESS` on this command list (not cleared by legacy `UAV(NULL)`, cleared on
    /// reset/split or after the legacy copy-barrier fallback transitions back to `COMMON`).
    pub(super) list_uav_written: AtomicBool,
    pub(super) last_global_sb: std::sync::atomic::AtomicU32,
    pub(super) last_global_sa: std::sync::atomic::AtomicU32,
    pub(super) last_global_ab: std::sync::atomic::AtomicU32,
    pub(super) last_global_aa: std::sync::atomic::AtomicU32,
    pub(super) state: Mutex<State>,
}

impl Default for BindEntry {
    fn default() -> Self {
        Self {
            live: AtomicBool::new(true),
            uma_uav_dirty: AtomicBool::new(true),
            rt_ds_dirty: AtomicBool::new(true),
            last_global_valid: AtomicBool::new(false),
            legacy_uav_only: AtomicBool::new(false),
            list_uav_written: AtomicBool::new(false),
            last_global_sb: std::sync::atomic::AtomicU32::new(0),
            last_global_sa: std::sync::atomic::AtomicU32::new(0),
            last_global_ab: std::sync::atomic::AtomicU32::new(0),
            last_global_aa: std::sync::atomic::AtomicU32::new(0),
            state: Mutex::new(State::default()),
        }
    }
}

pub(super) const STATE_CACHE_ENTRIES: usize = 4;

pub(super) struct BindStateCache {
    pub(super) entries: [Option<(usize, Weak<BindEntry>)>; STATE_CACHE_ENTRIES],
    pub(super) next: usize,
}

impl BindStateCache {
    pub(super) fn get(&mut self, key: usize) -> Option<Arc<BindEntry>> {
        for slot in &mut self.entries {
            let Some((cached_key, cached)) = slot else { continue };
            if *cached_key != key {
                continue;
            }
            let entry = cached.upgrade();
            if entry.as_ref().is_some_and(|entry| entry.live.load(Ordering::Acquire)) {
                return entry;
            }
            *slot = None;
            return None;
        }
        None
    }

    pub(super) fn insert(&mut self, key: usize, entry: &Arc<BindEntry>) {
        if let Some(slot) = self.entries.iter_mut().find(|slot| slot.as_ref().is_some_and(|(cached, _)| *cached == key)) {
            *slot = Some((key, Arc::downgrade(entry)));
            return;
        }
        if let Some(slot) = self.entries.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some((key, Arc::downgrade(entry)));
            return;
        }
        self.entries[self.next] = Some((key, Arc::downgrade(entry)));
        self.next = (self.next + 1) % STATE_CACHE_ENTRIES;
    }
}

thread_local! {
    static STATE_CACHE: RefCell<BindStateCache> = const { RefCell::new(BindStateCache {
        entries: [const { None }; STATE_CACHE_ENTRIES],
        next: 0,
    }) };
    /// Single-slot strong MRU cache for the recording thread's active command list.
    /// Accessed via `Cell::take` / `Cell::replace` so steady-state hits perform zero
    /// `Weak::upgrade` / `Arc::drop` atomic refcount RMWs and stay panic- and reentrancy-safe.
    static LAST_ENTRY: std::cell::Cell<Option<(usize, Arc<BindEntry>)>> = const { std::cell::Cell::new(None) };
}

#[inline]
fn take_last_entry(key: usize) -> Option<Arc<BindEntry>> {
    LAST_ENTRY.with(|cell| {
        let slot = cell.take()?;
        if slot.0 == key {
            if slot.1.live.load(Ordering::Acquire) {
                return Some(slot.1);
            }
            return None;
        }
        cell.set(Some(slot));
        None
    })
}

#[inline]
fn restore_last_entry(key: usize, entry: Arc<BindEntry>) {
    if entry.live.load(Ordering::Acquire) {
        let prev = LAST_ENTRY.with(|cell| cell.replace(Some((key, entry))));
        drop(prev);
    }
}

/// Evict any thread-local strong MRU reference to `key` on the calling thread immediately upon
/// removal/replacement (other threads evict lazily on their next access via `entry.live`).
#[inline]
fn evict_tls_entry(key: usize) {
    let evicted = LAST_ENTRY.with(|cell| match cell.take() {
        Some((k, e)) if k == key => Some(e),
        other => {
            cell.set(other);
            None
        }
    });
    drop(evicted);
}

pub(super) struct BindStateRegistry {
    pub(super) shards: [Mutex<Option<HashMap<usize, Arc<BindEntry>>>>; STATE_SHARDS],
}

impl BindStateRegistry {
    const fn new() -> Self {
        Self { shards: [const { Mutex::new(None) }; STATE_SHARDS] }
    }

    pub(super) fn get(&self, key: usize) -> Option<Arc<BindEntry>> {
        self.shards[state_shard_index(key)].lock().unwrap().as_ref()?.get(&key).cloned()
    }

    pub(super) fn get_or_insert(&self, key: usize) -> Arc<BindEntry> {
        self.shards[state_shard_index(key)]
            .lock()
            .unwrap()
            .get_or_insert_with(HashMap::new)
            .entry(key)
            .or_default()
            .clone()
    }

    #[cfg(feature = "pipeline-resolution-bench")]
    fn insert(&self, key: usize, entry: Arc<BindEntry>) -> Option<Arc<BindEntry>> {
        let mut shard = self.shards[state_shard_index(key)].lock().unwrap();
        let replaced = shard.get_or_insert_with(HashMap::new).insert(key, entry);
        if let Some(entry) = &replaced {
            entry.live.store(false, Ordering::Release);
        }
        drop(shard);
        if replaced.is_some() {
            evict_tls_entry(key);
        }
        replaced
    }

    pub(super) fn remove(&self, key: usize) -> Option<Arc<BindEntry>> {
        let mut shard = self.shards[state_shard_index(key)].lock().unwrap();
        let removed = shard.as_mut()?.remove(&key);
        if let Some(entry) = &removed {
            entry.live.store(false, Ordering::Release);
        }
        drop(shard);
        if removed.is_some() {
            evict_tls_entry(key);
        }
        removed
    }
}

#[inline]
pub(super) fn state_shard_index(key: usize) -> usize {
    let mut mixed = (key >> 4).wrapping_mul(0x9E37_79B1);
    mixed ^= mixed >> 16;
    mixed & (STATE_SHARDS - 1)
}

pub(super) static STATES: BindStateRegistry = BindStateRegistry::new();

#[inline]
fn state_entry(key: usize) -> Arc<BindEntry> {
    if let Some(entry) = take_last_entry(key) {
        return entry;
    }
    if let Some(entry) = STATE_CACHE.with(|cache| cache.borrow_mut().get(key)) {
        return entry;
    }
    let entry = STATES.get_or_insert(key);
    STATE_CACHE.with(|cache| cache.borrow_mut().insert(key, &entry));
    entry
}

mod activity_counts;
static COUNTS: activity_counts::ActivityCounts = activity_counts::ActivityCounts::new();

#[cfg(test)]
pub(super) fn activity_snapshot() -> [u64; 5] {
    COUNTS.snapshot()
}

/// draws and dispatches of console code so far (`UCL_ACTIVITY`)
pub fn activity() -> (u64, u64) {
    (COUNTS.total(DRAWS), COUNTS.total(DISPATCHES))
}

/// total draws executed, including untranslated `DRAWS_PC` draws.
pub fn draws_including_pc() -> u64 {
    COUNTS.total(DRAWS).saturating_add(COUNTS.total(DRAWS_PC))
}
pub(super) const DRAWS: usize = 0;
pub(super) const DRAWS_SKIPPED: usize = 1;
pub(super) const DRAWS_PC: usize = 2;
pub(super) const DISPATCHES: usize = 3;
pub(super) const DISPATCHES_SKIPPED: usize = 4;

pub(super) fn count(k: usize) {
    use super::super::capture::Outcome;
    super::super::capture::outcome(match k {
        DRAWS | DISPATCHES => Outcome::Ran,
        DRAWS_PC => Outcome::Pc,
        _ => Outcome::Skipped,
    });
    if COUNTS.increment(k) {
        let c = COUNTS.snapshot();
        let (allocators, blocks) = console_list::pending_blocks();
        let (coherent_used, coherent_total, sparse_used) = crate::gpu::uma::get()
            .map_or((0, 0, 0), |u| (u.used() >> 20, u.size() >> 20, u.sparse_used() >> 20));
        crate::xlog_info!(
            "D3D12.X: console code so far: {} draws with translated pipelines ({} skipped, {} with PC pipelines), {} dispatches ({} skipped); coherent {coherent_used}/{coherent_total} MB, sparse {sparse_used} MB, {blocks} blocks held for {allocators} allocators",
            c[DRAWS], c[DRAWS_SKIPPED], c[DRAWS_PC], c[DISPATCHES], c[DISPATCHES_SKIPPED],
        );
    }
}

pub(super) fn with<R>(list: *mut c_void, f: impl FnOnce(&mut State) -> R) -> R {
    let key = list as usize;
    loop {
        let entry = state_entry(key);
        let mut state = entry.state.lock().unwrap();
        if !entry.live.load(Ordering::Acquire) {
            drop(state);
            continue;
        }
        let out = f(&mut state);
        drop(state);
        restore_last_entry(key, entry);
        return out;
    }
}

pub(super) fn with_if_present<R>(list: *mut c_void, f: impl FnOnce(&mut State) -> R) -> Option<R> {
    if list.is_null() {
        return None;
    }
    let key = list as usize;
    loop {
        let entry = match take_last_entry(key)
            .or_else(|| STATE_CACHE.with(|cache| cache.borrow_mut().get(key)))
        {
            Some(entry) => entry,
            None => {
                let entry = STATES.get(key)?;
                STATE_CACHE.with(|cache| cache.borrow_mut().insert(key, &entry));
                entry
            }
        };
        let mut state = entry.state.lock().unwrap();
        if !entry.live.load(Ordering::Acquire) {
            drop(state);
            continue;
        }
        let out = f(&mut state);
        drop(state);
        restore_last_entry(key, entry);
        return Some(out);
    }
}

#[inline]
fn update_entry_if_present(list: *mut c_void, f: impl FnOnce(&BindEntry)) {
    if list.is_null() {
        return;
    }
    let key = list as usize;
    if let Some(entry) = take_last_entry(key)
        .or_else(|| STATE_CACHE.with(|cache| cache.borrow_mut().get(key)))
    {
        f(&entry);
        restore_last_entry(key, entry);
        return;
    }
    if let Some(entry) = STATES.get(key) {
        f(&entry);
        STATE_CACHE.with(|cache| cache.borrow_mut().insert(key, &entry));
        restore_last_entry(key, entry);
    }
}

#[inline]
fn update_live_entry(list: *mut c_void, mut f: impl FnMut(&BindEntry)) {
    if list.is_null() {
        return;
    }
    let key = list as usize;
    loop {
        let entry = state_entry(key);
        if !entry.live.load(Ordering::Acquire) {
            continue;
        }
        f(&entry);
        if entry.live.load(Ordering::Acquire) {
            restore_last_entry(key, entry);
            return;
        }
    }
}

#[inline]
fn query_entry(list: *mut c_void, default: bool, f: impl FnOnce(&BindEntry) -> bool) -> bool {
    if list.is_null() {
        return default;
    }
    let key = list as usize;
    if let Some(entry) = take_last_entry(key)
        .or_else(|| STATE_CACHE.with(|cache| cache.borrow_mut().get(key)))
    {
        let out = f(&entry);
        restore_last_entry(key, entry);
        return out;
    }
    match STATES.get(key) {
        Some(entry) => {
            STATE_CACHE.with(|cache| cache.borrow_mut().insert(key, &entry));
            let out = f(&entry);
            restore_last_entry(key, entry);
            out
        }
        None => default,
    }
}

/// Mark `list` as having recorded compute/UAV/UMA/copy GPU work since its last global UMA/UAV
/// barrier. Lock-free on the TLS-cached recording thread; does not insert a new entry if `list`
/// is not tracked (an unseen list is already fail-closed dirty).
pub(in crate::hle::d3d12x) fn mark_uav_dirty(list: *mut c_void) {
    update_entry_if_present(list, |entry| {
        if entry.last_global_valid.load(Ordering::Acquire) {
            entry.last_global_valid.store(false, Ordering::Release);
        }
        if entry.legacy_uav_only.load(Ordering::Acquire) {
            entry.legacy_uav_only.store(false, Ordering::Release);
        }
        if !entry.list_uav_written.load(Ordering::Acquire) {
            entry.list_uav_written.store(true, Ordering::Release);
        }
        if !entry.uma_uav_dirty.load(Ordering::Acquire) {
            entry.uma_uav_dirty.store(true, Ordering::Release);
        }
    });
}

/// Mark `list` as having recorded RT, depth/stencil, resolve, or draw work that may write both
/// RT/DS surfaces and shaders' UMA/UAV memory since the last full global sync.
pub(in crate::hle::d3d12x) fn mark_rt_ds_dirty(list: *mut c_void) {
    update_entry_if_present(list, |entry| {
        if entry.last_global_valid.load(Ordering::Acquire) {
            entry.last_global_valid.store(false, Ordering::Release);
        }
        if entry.legacy_uav_only.load(Ordering::Acquire) {
            entry.legacy_uav_only.store(false, Ordering::Release);
        }
        if !entry.list_uav_written.load(Ordering::Acquire) {
            entry.list_uav_written.store(true, Ordering::Release);
        }
        if !entry.rt_ds_dirty.load(Ordering::Acquire) {
            entry.rt_ds_dirty.store(true, Ordering::Release);
        }
        if !entry.uma_uav_dirty.load(Ordering::Acquire) {
            entry.uma_uav_dirty.store(true, Ordering::Release);
        }
    });
}

/// Reset per-recording dirty flags on command-list creation, reset, or split: prior queue work on
/// an earlier command list may leave both UMA/UAV and RT/DS caches dirty (`uma_uav_dirty = true`,
/// `rt_ds_dirty = true`), so the first barrier on a fresh/reset/split `DIRECT` list fails closed
/// across command-list boundaries until a full global sync clears `rt_ds_dirty`.
pub(in crate::hle::d3d12x) fn reset_uav_dirty(list: *mut c_void) {
    update_entry_if_present(list, |entry| {
        if entry.last_global_valid.load(Ordering::Acquire) {
            entry.last_global_valid.store(false, Ordering::Release);
        }
        if entry.legacy_uav_only.load(Ordering::Acquire) {
            entry.legacy_uav_only.store(false, Ordering::Release);
        }
        if entry.list_uav_written.load(Ordering::Acquire) {
            entry.list_uav_written.store(false, Ordering::Release);
        }
        if !entry.uma_uav_dirty.load(Ordering::Acquire) {
            entry.uma_uav_dirty.store(true, Ordering::Release);
        }
        if !entry.rt_ds_dirty.load(Ordering::Acquire) {
            entry.rt_ds_dirty.store(true, Ordering::Release);
        }
    });
}

/// Record the most recently emitted global barrier on `list` when no intervening GPU work ran.
pub(in crate::hle::d3d12x) fn note_last_global_barrier(
    list: *mut c_void,
    gb: &windows::Win32::Graphics::Direct3D12::D3D12_GLOBAL_BARRIER,
) {
    update_live_entry(list, |entry| {
        entry.last_global_valid.store(false, Ordering::Release);
        entry.last_global_sb.store(gb.SyncBefore.0 as u32, Ordering::Release);
        entry.last_global_sa.store(gb.SyncAfter.0 as u32, Ordering::Release);
        entry.last_global_ab.store(gb.AccessBefore.0 as u32, Ordering::Release);
        entry.last_global_aa.store(gb.AccessAfter.0 as u32, Ordering::Release);
        entry.last_global_valid.store(true, Ordering::Release);
    });
}

/// Read the most recently emitted global barrier on `list` if no GPU work executed since.
pub(in crate::hle::d3d12x) fn last_global_barrier(
    list: *mut c_void,
) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_GLOBAL_BARRIER> {
    use windows::Win32::Graphics::Direct3D12::*;
    if list.is_null() {
        return None;
    }
    let key = list as usize;
    let load = |entry: &BindEntry| -> Option<D3D12_GLOBAL_BARRIER> {
        if !entry.last_global_valid.load(Ordering::Acquire) {
            return None;
        }
        let gb = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(entry.last_global_sb.load(Ordering::Acquire) as i32),
            SyncAfter: D3D12_BARRIER_SYNC(entry.last_global_sa.load(Ordering::Acquire) as i32),
            AccessBefore: D3D12_BARRIER_ACCESS(entry.last_global_ab.load(Ordering::Acquire) as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(entry.last_global_aa.load(Ordering::Acquire) as i32),
        };
        entry.last_global_valid.load(Ordering::Acquire).then_some(gb)
    };
    if let Some(entry) = take_last_entry(key)
        .or_else(|| STATE_CACHE.with(|cache| cache.borrow_mut().get(key)))
    {
        let out = load(&entry);
        restore_last_entry(key, entry);
        return out;
    }
    let entry = STATES.get(key)?;
    STATE_CACHE.with(|cache| cache.borrow_mut().insert(key, &entry));
    let out = load(&entry);
    restore_last_entry(key, entry);
    out
}

/// Mark `list`'s UMA/UAV dirty flag clean after a full queue-legal shader/UMA global barrier.
/// Leaves `rt_ds_dirty` intact so follow-up RT/DS/Resolve global barriers are never elided.
pub(in crate::hle::d3d12x) fn clear_uma_uav_dirty(list: *mut c_void) {
    update_live_entry(list, |entry| {
        entry.uma_uav_dirty.store(false, Ordering::Release);
    });
}

/// Mark `list`'s RT/DS/Resolve dirty flag clean after a full RT/DS-covering global sync.
pub(in crate::hle::d3d12x) fn clear_rt_ds_dirty(list: *mut c_void) {
    update_live_entry(list, |entry| {
        entry.rt_ds_dirty.store(false, Ordering::Release);
        entry.legacy_uav_only.store(false, Ordering::Release);
    });
}

/// Mark `list` clean for both UMA/UAV and RT/DS work (e.g. after full `SYNC_ALL / ACCESS_COMMON`
/// global sync). Never call after a scoped `UAV(Some(res))` or legacy `UAV(NULL)`.
pub(in crate::hle::d3d12x) fn clear_uav_dirty(list: *mut c_void) {
    update_live_entry(list, |entry| {
        entry.uma_uav_dirty.store(false, Ordering::Release);
        entry.rt_ds_dirty.store(false, Ordering::Release);
        entry.legacy_uav_only.store(false, Ordering::Release);
    });
}

/// Update barrier state after emitting a legacy null `D3D12_RESOURCE_BARRIER_TYPE_UAV(NULL)`:
/// invalidates any cached `last_global_barrier` (because legacy `UAV(NULL)` ONLY orders
/// `UNORDERED_ACCESS`, NEVER `COPY`, `RENDER_TARGET`, `DEPTH_STENCIL`, or `SHADER_RESOURCE`
/// transitions) and marks `legacy_uav_only = true` so subsequent enhanced `#146` `COPY` and
/// `RT -> SRV` barriers are never clean-elided while preserving legacy `UAV(NULL)` elision.
pub(in crate::hle::d3d12x) fn clear_after_legacy_uav_barrier(list: *mut c_void) {
    update_live_entry(list, |entry| {
        entry.uma_uav_dirty.store(false, Ordering::Release);
        entry.rt_ds_dirty.store(false, Ordering::Release);
        entry.last_global_valid.store(false, Ordering::Release);
        entry.legacy_uav_only.store(true, Ordering::Release);
    });
}

/// True iff the list's current clean mark came solely from a legacy null `UAV` barrier with no
/// subsequent full enhanced global sync or intervening GPU work.
pub(in crate::hle::d3d12x) fn is_legacy_uav_only(list: *mut c_void) -> bool {
    query_entry(list, false, |entry| entry.legacy_uav_only.load(Ordering::Acquire))
}

/// True iff UAV/compute/draw/copy work may have promoted a `COMMON` UMA window buffer into
/// `UNORDERED_ACCESS` on `list` since reset/split or the last legacy copy-barrier fallback.
pub(in crate::hle::d3d12x) fn has_list_uav_write(list: *mut c_void) -> bool {
    query_entry(list, false, |entry| entry.list_uav_written.load(Ordering::Acquire))
}

/// Update barrier state after the legacy copy-barrier fallback emitted `UAV(NULL)` alongside
/// real buffer transitions (`before -> target -> COMMON`, or `UAV(NULL)` alone when zero buffers
/// need protection). Clears `uma_uav_dirty`, `rt_ds_dirty`, and `last_global_valid` (`UAV(NULL)`
/// earns that). When `buffers_named` is true, sets `legacy_uav_only = true` and leaves
/// `list_uav_written` untouched because only the buffers named in this plan were transitioned:
/// subsequent copy barriers for any buffer are still emitted (starting from `UNORDERED_ACCESS`),
/// while pure shader-to-shader UAV repeats can still be elided.
pub(in crate::hle::d3d12x) fn clear_after_copy_barrier_fallback(
    list: *mut c_void,
    buffers_named: bool,
) {
    update_live_entry(list, |entry| {
        entry.uma_uav_dirty.store(false, Ordering::Release);
        entry.rt_ds_dirty.store(false, Ordering::Release);
        entry.last_global_valid.store(false, Ordering::Release);
        if buffers_named {
            entry.legacy_uav_only.store(true, Ordering::Release);
        } else {
            entry.legacy_uav_only.store(false, Ordering::Release);
            entry.list_uav_written.store(false, Ordering::Release);
        }
    });
}

/// True unless a full UMA/UAV-covering global barrier ran with no intervening GPU work, reset, or
/// split. Fail-closed (`true`) for null or unseen lists.
pub(in crate::hle::d3d12x) fn is_uma_uav_dirty(list: *mut c_void) -> bool {
    query_entry(list, true, |entry| entry.uma_uav_dirty.load(Ordering::Acquire))
}

/// True if RT/DS/Resolve or draw work may have run on `list` (or a prior command list on the same
/// queue) since the last full RT/DS-covering global sync (or legacy `UAV(NULL)`). Fail-closed
/// (`true`) on creation, reset, split, and for null or unseen lists.
pub(in crate::hle::d3d12x) fn is_rt_ds_dirty(list: *mut c_void) -> bool {
    query_entry(list, true, |entry| entry.rt_ds_dirty.load(Ordering::Acquire))
}

/// True if either UMA/UAV or RT/DS work may still need a full global barrier on `list`.
/// Fail-closed (`true`) for null or unseen lists.
pub(in crate::hle::d3d12x) fn is_uav_dirty(list: *mut c_void) -> bool {
    query_entry(list, true, |entry| {
        entry.uma_uav_dirty.load(Ordering::Acquire) || entry.rt_ds_dirty.load(Ordering::Acquire)
    })
}

/// Opaque fixture for measuring the actual retained-pipeline state snapshot without a device.
#[cfg(feature = "pipeline-resolution-bench")]
#[doc(hidden)]
pub struct BindStateBench {
    _resolutions: Vec<super::super::pso_async::PipelineResolutionBench>,
    lists: Vec<usize>,
    _keys: Vec<Box<u8>>,
}

#[cfg(feature = "pipeline-resolution-bench")]
impl BindStateBench {
    pub fn new(workers: usize) -> Self {
        assert!(workers != 0);
        let resolutions = (0..workers)
            .map(|_| super::super::pso_async::PipelineResolutionBench::new())
            .collect::<Vec<_>>();
        let keys = (0..workers * STATE_SHARDS).map(|index| Box::new(index as u8)).collect::<Vec<_>>();
        let mut used_shards = [false; STATE_SHARDS];
        let lists = keys
            .iter()
            .map(|key| (&**key as *const u8) as usize)
            .filter(|&list| {
                let shard = state_shard_index(list);
                !std::mem::replace(&mut used_shards[shard], true)
            })
            .take(workers)
            .collect::<Vec<_>>();
        assert_eq!(lists.len(), workers, "benchmark keys did not cover enough bind shards");
        for (worker, &list) in lists.iter().enumerate() {
            let entry = Arc::new(BindEntry {
                live: AtomicBool::new(true),
                uma_uav_dirty: AtomicBool::new(true),
                rt_ds_dirty: AtomicBool::new(true),
                last_global_valid: AtomicBool::new(false),
                legacy_uav_only: AtomicBool::new(false),
                list_uav_written: AtomicBool::new(false),
                last_global_sb: std::sync::atomic::AtomicU32::new(0),
                last_global_sa: std::sync::atomic::AtomicU32::new(0),
                last_global_ab: std::sync::atomic::AtomicU32::new(0),
                last_global_aa: std::sync::atomic::AtomicU32::new(0),
                state: Mutex::new(State {
                    pso: worker + 1,
                    resolution: Some(resolutions[worker].retained_resolution()),
                    ..Default::default()
                }),
            });
            assert!(STATES.insert(list, entry).is_none());
        }
        Self { _resolutions: resolutions, lists, _keys: keys }
    }

    #[inline(never)]
    pub fn snapshot_worker(&self, worker: usize) -> usize {
        let (pso, resolution) = with(self.lists[worker] as *mut c_void, |state| {
            (state.pso, state.resolution.clone())
        });
        std::hint::black_box(resolution);
        pso
    }

    #[inline(never)]
    pub fn snapshot_workers_serial(&self, workers: usize, batch: usize) -> usize {
        let mut checksum = 0usize;
        for worker in 0..workers {
            for _ in 0..batch {
                checksum = checksum.wrapping_add(self.snapshot_worker(worker).rotate_left(worker as u32));
            }
        }
        checksum
    }
}

#[cfg(feature = "pipeline-resolution-bench")]
impl Drop for BindStateBench {
    fn drop(&mut self) {
        let removed = self.lists.iter().filter_map(|&list| STATES.remove(list)).collect::<Vec<_>>();
        drop(removed);
    }
}

//! The bind state of each command list, found by the list, and the counts of draws and dispatches.
use super::*;

pub(super) const STATE_SHARDS: usize = 64;

pub(super) struct BindEntry {
    pub(super) live: AtomicBool,
    /// Whether GPU work may have executed on this command list since the last global `UAV(NULL)`
    /// barrier. Defaults to `true` (fail-closed) so the first `UAV(NULL)` on a fresh/reset/split
    /// list (which may synchronize against a previous command list on the queue) is never elided.
    pub(super) uav_dirty: AtomicBool,
    pub(super) state: Mutex<State>,
}

impl Default for BindEntry {
    fn default() -> Self {
        Self {
            live: AtomicBool::new(true),
            uav_dirty: AtomicBool::new(true),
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

/// draws / dispatches of console code: with a translated pipeline, skipped, with a PC one
pub(super) static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// draws and dispatches of console code so far (`UCL_ACTIVITY`)
pub fn activity() -> (u64, u64) {
    (COUNTS[DRAWS].load(Ordering::Relaxed), COUNTS[DISPATCHES].load(Ordering::Relaxed))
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
    let n = COUNTS[k].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() && n >= 64 {
        let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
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

/// Mark `list` as having recorded GPU work (or reset/split) since its last global `UAV(NULL)`
/// barrier. Lock-free on the TLS-cached recording thread; does not insert a new entry if `list`
/// is not tracked (an unseen list is already fail-closed dirty).
pub(in crate::hle::d3d12x) fn mark_uav_dirty(list: *mut c_void) {
    if list.is_null() {
        return;
    }
    let key = list as usize;
    if let Some(entry) = take_last_entry(key)
        .or_else(|| STATE_CACHE.with(|cache| cache.borrow_mut().get(key)))
    {
        if !entry.uav_dirty.load(Ordering::Acquire) {
            entry.uav_dirty.store(true, Ordering::Release);
        }
        restore_last_entry(key, entry);
        return;
    }
    if let Some(entry) = STATES.get(key) {
        if !entry.uav_dirty.load(Ordering::Acquire) {
            entry.uav_dirty.store(true, Ordering::Release);
        }
        STATE_CACHE.with(|cache| cache.borrow_mut().insert(key, &entry));
        restore_last_entry(key, entry);
    }
}

/// Mark `list` clean after an actual global `UAV(NULL)` barrier was emitted on it. Never call
/// after a scoped `UAV(Some(res))` barrier (which leaves other resources dirty).
pub(in crate::hle::d3d12x) fn clear_uav_dirty(list: *mut c_void) {
    if list.is_null() {
        return;
    }
    let key = list as usize;
    loop {
        let entry = state_entry(key);
        if !entry.live.load(Ordering::Acquire) {
            continue;
        }
        entry.uav_dirty.store(false, Ordering::Release);
        if entry.live.load(Ordering::Acquire) {
            restore_last_entry(key, entry);
            return;
        }
    }
}

/// True unless a global `UAV(NULL)` barrier was already emitted on this command list with no
/// intervening GPU work, reset, or split. Fail-closed (`true`) for null or unseen lists.
pub(in crate::hle::d3d12x) fn is_uav_dirty(list: *mut c_void) -> bool {
    if list.is_null() {
        return true;
    }
    let key = list as usize;
    if let Some(entry) = take_last_entry(key)
        .or_else(|| STATE_CACHE.with(|cache| cache.borrow_mut().get(key)))
    {
        let dirty = entry.uav_dirty.load(Ordering::Acquire);
        restore_last_entry(key, entry);
        return dirty;
    }
    match STATES.get(key) {
        Some(entry) => {
            STATE_CACHE.with(|cache| cache.borrow_mut().insert(key, &entry));
            let dirty = entry.uav_dirty.load(Ordering::Acquire);
            restore_last_entry(key, entry);
            dirty
        }
        None => true,
    }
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
                uav_dirty: AtomicBool::new(true),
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

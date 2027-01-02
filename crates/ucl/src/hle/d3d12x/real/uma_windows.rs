//! The windows of unified memory on the GPU: their heaps, buffers and addresses.
use super::*;

/// Each UMA window as one D3D12 buffer (placed in a heap opened over the process memory):
/// `mem`, `mem1`.. of recompiled shaders. (buffer, GPU VA) per window, kept for the process
/// lifetime.
pub(super) static UMA_BUFFER: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
/// the committed UMA windows opened as D3D12 heaps (indexed by window `k`; `None` for sparse windows)
/// Window heaps for `CreatePlacedResource` inside coherent UMA windows: for each window `k`,
/// contiguous `(seg_offset, seg_len, heap_raw)` segments (1 entry for single-heap windows, N for
/// `UCL_UMA_DRIVER=mixed:...`).
static UMA_HEAPS: Mutex<Vec<Vec<(usize, usize, usize)>>> = Mutex::new(Vec::new());
/// Coherent UMA bytes counted by DXGI for the device that opened them: `(device_raw, non_local, local)`.
/// Shadowed windows are omitted because their CPU and GPU allocations are separate.
static UMA_DXGI_BYTES: Mutex<(usize, u64, u64)> = Mutex::new((0, 0, 0));

/// Coherent UMA bytes counted by DXGI for `device`: `(non_local, local)`.
/// Never initializes the UMA region.
pub(crate) fn uma_dxgi_bytes_for(device: usize) -> (u64, u64) {
    let &(dev, non_local, local) = &*UMA_DXGI_BYTES.lock().unwrap();
    if dev == device && device != 0 { (non_local, local) } else { (0, 0) }
}

pub(super) fn uma_heap_for(k: usize, offset: usize, len: usize) -> Option<(usize, usize)> {
    let g = UMA_HEAPS.lock().unwrap();
    let segs = g.get(k)?;
    for &(seg_off, seg_len, heap_raw) in segs {
        if offset >= seg_off && offset.saturating_add(len) <= seg_off.saturating_add(seg_len) {
            return Some((heap_raw, offset - seg_off));
        }
    }
    None
}

/// Pure segment-spanning helper: given contiguous `(seg_off, seg_len, heap_raw)` segments and a
/// 64 KiB-aligned `offset` with `len > 0`, returns `Vec<(res_tile_start, heap_tile_start,
/// tile_count, heap_raw)>` when `[offset, aligned_end)` is completely covered by **2 or more**
/// segments. Returns `None` if it fits in 1 segment, overflows, is unaligned, or leaves a gap.
pub(super) fn spanning_tiles(segs: &[(usize, usize, usize)], offset: usize, len: usize) -> Option<Vec<(u32, u32, u32, usize)>> {
    const TILE: usize = 0x1_0000;
    if len == 0 || (offset & (TILE - 1)) != 0 {
        return None;
    }
    let end = offset.checked_add(len)?.checked_add(TILE - 1)? & !(TILE - 1);
    let mut cur = offset;
    let mut spans = Vec::new();
    for &(seg_off, seg_len, heap_raw) in segs {
        if (seg_off & (TILE - 1)) != 0 || (seg_len & (TILE - 1)) != 0 {
            return None;
        }
        let seg_end = seg_off.checked_add(seg_len)?;
        if cur >= seg_off && cur < seg_end {
            let take_end = end.min(seg_end);
            let res_tile = u32::try_from((cur - offset) / TILE).ok()?;
            let heap_tile = u32::try_from((cur - seg_off) / TILE).ok()?;
            let tile_count = u32::try_from((take_end - cur) / TILE).ok()?;
            if tile_count != 0 {
                spans.push((res_tile, heap_tile, tile_count, heap_raw));
            }
            cur = take_end;
            if cur == end {
                break;
            }
        }
    }
    (cur == end && spans.len() >= 2).then_some(spans)
}

/// When `[offset, offset + len)` in coherent window `k` crosses 2+ segments of a `mixed:` window,
/// returns the 64 KiB tile spans needed to back a reserved buffer across those segments.
pub(super) fn uma_heaps_spanning(k: usize, offset: usize, len: usize) -> Option<Vec<(u32, u32, u32, usize)>> {
    let g = UMA_HEAPS.lock().unwrap();
    let segs = g.get(k)?;
    spanning_tiles(segs, offset, len)
}

#[cfg(test)]
pub(super) fn set_test_uma_heaps(k: usize, segs: Vec<(usize, usize, usize)>) {
    let mut g = UMA_HEAPS.lock().unwrap();
    if g.len() <= k {
        g.resize_with(k + 1, Vec::new);
    }
    g[k] = segs;
}
/// console buffers placed in unified memory: resource → (address, bytes)
/// address, bytes, whether UCL allocated the memory (not: the title's own, CreatePlacedResourceX)
type UmaBuffer = (usize, usize, bool);

/// Sorted interval index `(va, end, res)` with prefix-max-end for O(log N) VA-overlap queries
/// without scanning every live or pending-`late_release` console buffer linearly.
#[derive(Default)]
struct VaOverlapIndex {
    entries: Vec<(usize, usize, usize)>,
    prefix_max_end: Vec<usize>,
    dirty: bool,
}

impl VaOverlapIndex {
    #[inline]
    fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    fn rebuild_from(&mut self, iter: impl Iterator<Item = (usize, usize, usize)>) {
        self.entries.clear();
        for (va, bytes, res) in iter {
            if bytes > 0 {
                let end = va.saturating_add(bytes);
                if end > va {
                    self.entries.push((va, end, res));
                }
            }
        }
        self.entries.sort_unstable();
        self.prefix_max_end.clear();
        self.prefix_max_end.reserve(self.entries.len());
        let mut max_end = 0usize;
        for &(_, end, _) in &self.entries {
            if end > max_end {
                max_end = end;
            }
            self.prefix_max_end.push(max_end);
        }
        self.dirty = false;
    }

    /// True iff any indexed entry (with `res != exclude` when `exclude != 0`) overlaps `[va, end)`.
    fn any_overlap(&self, va: usize, end: usize, exclude: usize) -> bool {
        debug_assert!(!self.dirty);
        if self.entries.is_empty() || va >= end {
            return false;
        }
        let hi = self.entries.partition_point(|&(p, _, _)| p < end);
        if hi == 0 || self.prefix_max_end[hi - 1] <= va {
            return false;
        }
        let lo = self.prefix_max_end[..hi].partition_point(|&m| m <= va);
        if exclude == 0 || self.entries[lo].2 != exclude {
            return true;
        }
        self.entries[lo + 1..hi]
            .iter()
            .any(|&(_, e, r)| r != exclude && e > va)
    }

    /// Find the unique entry overlapping `[va, end)`:
    /// - `Ok(None)`: zero entries overlap
    /// - `Ok(Some(res))`: exactly one entry overlaps
    /// - `Err(())`: two or more distinct entries overlap (ambiguous)
    fn unique_overlap(&self, va: usize, end: usize) -> Result<Option<usize>, ()> {
        debug_assert!(!self.dirty);
        if self.entries.is_empty() || va >= end {
            return Ok(None);
        }
        let hi = self.entries.partition_point(|&(p, _, _)| p < end);
        if hi == 0 || self.prefix_max_end[hi - 1] <= va {
            return Ok(None);
        }
        let lo = self.prefix_max_end[..hi].partition_point(|&m| m <= va);
        let first = self.entries[lo].2;
        for &(_, e, r) in &self.entries[lo + 1..hi] {
            if e > va && r != first {
                return Err(());
            }
        }
        Ok(Some(first))
    }

    /// Remaining bytes from `va` to the end of the tightest indexed entry covering `va`
    /// (`start <= va < end`), or `None` if no entry covers `va`.
    fn room_at(&self, va: usize) -> Option<u64> {
        debug_assert!(!self.dirty);
        if self.entries.is_empty() {
            return None;
        }
        let hi = self.entries.partition_point(|&(p, _, _)| p <= va);
        if hi == 0 || self.prefix_max_end[hi - 1] <= va {
            return None;
        }
        let lo = self.prefix_max_end[..hi].partition_point(|&m| m <= va);
        let mut best: Option<(usize, usize)> = None;
        for &(p, e, _) in &self.entries[lo..hi] {
            if e > va {
                let len = e - p;
                let room = e - va;
                if best.is_none_or(|(best_len, best_room)| {
                    len < best_len || (len == best_len && room < best_room)
                }) {
                    best = Some((len, room));
                }
            }
        }
        best.map(|(_, room)| room as u64)
    }
}

/// Console buffers placed in unified memory (`live`) plus released console buffers still held in
/// `late_release` for in-flight GPU work (`late_release`), both guarded by `UMA_BUFFERS` so
/// `res_release` transfers an entry from `live` to `late_release` atomically with zero gap.
#[derive(Default)]
struct UmaBuffersState {
    live: HashMap<usize, UmaBuffer>,
    /// Released console buffers still pending final disposal in `late_release`:
    /// `resource -> (va, bytes)`. Overlap probes fail closed while an entry is present here so a
    /// writer buffer released before `flush_two_pass` / `make_scaled_args_buffer` /
    /// `indirect_guard` / `#146` cannot be missed while its GPU writes are still in flight.
    late_release: HashMap<usize, (usize, usize)>,
    live_index: VaOverlapIndex,
    late_index: VaOverlapIndex,
}

impl UmaBuffersState {
    fn ensure_live_index(&mut self) {
        if self.live_index.dirty {
            self.live_index.rebuild_from(self.live.iter().map(|(&res, &(p, n, _))| (p, n, res)));
        }
    }

    fn ensure_late_index(&mut self) {
        if self.late_index.dirty {
            self.late_index.rebuild_from(self.late_release.iter().map(|(&res, &(p, n))| (p, n, res)));
        }
    }

    fn any_overlap(&mut self, va: usize, end: usize, exclude_live: usize) -> bool {
        if !self.late_release.is_empty() {
            self.ensure_late_index();
            if self.late_index.any_overlap(va, end, 0) {
                return true;
            }
        }
        if !self.live.is_empty() {
            self.ensure_live_index();
            if self.live_index.any_overlap(va, end, exclude_live) {
                return true;
            }
        }
        false
    }
}

static UMA_BUFFERS: Mutex<Option<UmaBuffersState>> = Mutex::new(None);
/// Sharded membership index mirroring `UMA_BUFFERS.live` keys so `res_release` on non-UMA
/// resources (e.g. textures) skips the global `UMA_BUFFERS` mutex completely.
static UMA_BUFFERS_INDEX: Sharded<()> = Sharded::new();
static UMA_BUFFERS_COUNT: AtomicUsize = AtomicUsize::new(0);
static LATE_RELEASE_UMA_BUFFERS_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Lifetime guard holding `UMA_BUFFERS` across `res_release`'s refcount decrement and removal so
/// `try_unique_console_buffer_at_va` can safely clone a strong `ID3D12Resource` while holding
/// `UMA_BUFFERS` without racing destruction (`last == true` or concurrent `!last && n == 0`).
pub(super) struct UmaBufferLifetimeGuard(std::sync::MutexGuard<'static, Option<UmaBuffersState>>);

/// Record a live console buffer in unified memory (and clear any stale `late_release` range for
/// the same pointer).
pub(super) fn record_uma_buffer(res: usize, p: usize, bytes: usize, owned: bool) {
    let mut g = UMA_BUFFERS.lock().unwrap();
    let st = g.get_or_insert_with(UmaBuffersState::default);
    if st.late_release.remove(&res).is_some() {
        st.late_index.mark_dirty();
        LATE_RELEASE_UMA_BUFFERS_COUNT.store(st.late_release.len(), Ordering::Release);
    }
    st.live.insert(res, (p, bytes, owned));
    st.live_index.mark_dirty();
    UMA_BUFFERS_INDEX.insert(res, ());
    UMA_BUFFERS_COUNT.store(st.live.len(), Ordering::Release);
}

/// Serialize `res_release` of a live UMA console buffer against `try_unique_console_buffer_at_va`
/// taking a strong COM reference. Non-UMA resources exit in one atomic load + sharded lookup
/// without touching `UMA_BUFFERS`.
pub(super) fn lock_uma_buffer_lifetime(res: usize) -> Option<UmaBufferLifetimeGuard> {
    if res == 0
        || UMA_BUFFERS_COUNT.load(Ordering::Acquire) == 0
        || !UMA_BUFFERS_INDEX.contains(res)
    {
        return None;
    }
    let g = UMA_BUFFERS.lock().unwrap();
    g.as_ref()
        .is_some_and(|st| st.live.contains_key(&res))
        .then_some(UmaBufferLifetimeGuard(g))
}

/// Remove `res` from `UMA_BUFFERS.live` while `res_release` holds [`UmaBufferLifetimeGuard`] at
/// logical zero. When `track_late_release` is true (`late_release` is holding the COM ref for
/// in-flight GPU work), atomically records its VA range in `UMA_BUFFERS.late_release` under the
/// same lock until `late_release::dispose_resource_final` calls [`forget_late_release_uma_buffer`].
pub(super) fn take_uma_buffer_locked(
    res: usize,
    guard: Option<&mut UmaBufferLifetimeGuard>,
    track_late_release: bool,
) -> Option<UmaBuffer> {
    let g = guard?;
    let st = g.0.as_mut()?;
    let gone = st.live.remove(&res);
    if gone.is_some() {
        st.live_index.mark_dirty();
        UMA_BUFFERS_INDEX.remove(res);
        UMA_BUFFERS_COUNT.store(st.live.len(), Ordering::Release);
    }
    if track_late_release {
        if let Some((p, bytes, _)) = gone {
            if bytes > 0 {
                st.late_release.insert(res, (p, bytes));
                st.late_index.mark_dirty();
                LATE_RELEASE_UMA_BUFFERS_COUNT.store(st.late_release.len(), Ordering::Release);
            }
        }
    }
    gone
}

/// Clear `res`'s pending `late_release` VA range right before `late_release::dispose_resource_final`
/// drops its final native reference (after all queues have passed the fence) or on `adopt`.
pub(in crate::hle::d3d12x) fn forget_late_release_uma_buffer(res: usize) {
    if res == 0 || LATE_RELEASE_UMA_BUFFERS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut g = UMA_BUFFERS.lock().unwrap();
    if let Some(st) = g.as_mut() {
        if st.late_release.remove(&res).is_some() {
            st.late_index.mark_dirty();
            LATE_RELEASE_UMA_BUFFERS_COUNT.store(st.late_release.len(), Ordering::Release);
        }
    }
}

#[cfg(test)]
pub(super) fn remove_test_uma_buffer(res: usize) {
    let mut g = UMA_BUFFERS.lock().unwrap();
    if let Some(st) = g.as_mut() {
        if st.live.remove(&res).is_some() {
            st.live_index.mark_dirty();
            UMA_BUFFERS_INDEX.remove(res);
            UMA_BUFFERS_COUNT.store(st.live.len(), Ordering::Release);
        }
        if st.late_release.remove(&res).is_some() {
            st.late_index.mark_dirty();
            LATE_RELEASE_UMA_BUFFERS_COUNT.store(st.late_release.len(), Ordering::Release);
        }
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn note_test_late_release_uma_buffer(res: usize, va: usize, bytes: usize) {
    let mut g = UMA_BUFFERS.lock().unwrap();
    let st = g.get_or_insert_with(UmaBuffersState::default);
    if bytes > 0 {
        st.late_release.insert(res, (va, bytes));
        st.late_index.mark_dirty();
        LATE_RELEASE_UMA_BUFFERS_COUNT.store(st.late_release.len(), Ordering::Release);
    }
}

/// Result of probing live and pending-`late_release` console buffers overlapping a UMA VA range.
#[derive(Debug)]
pub(in crate::hle::d3d12x) enum UniqueConsoleBuffer {
    /// Zero live or pending-`late_release` console buffers overlap the range.
    None,
    /// Exactly one live console buffer (and zero pending-`late_release` buffers) overlaps the
    /// range, returned as a strong `ID3D12Resource` cloned while holding `UMA_BUFFERS`.
    Unique(ID3D12Resource),
    /// Multiple live console buffers overlap, a released console buffer still pending in
    /// `late_release` overlaps the range, or COM reference cloning failed: fail closed to global
    /// `UAV(NULL)`.
    Ambiguous,
}

/// Where a console-created buffer lives in unified memory (its console GPU address).
/// Uses the sharded `UMA_BUFFERS_INDEX` fast-reject so non-console handles (textures, UMA window
/// buffers, UCL two-pass scratch buffers) exit without locking `UMA_BUFFERS`.
pub fn console_buffer(res: usize) -> Option<(usize, usize)> {
    if res == 0
        || UMA_BUFFERS_COUNT.load(Ordering::Acquire) == 0
        || !UMA_BUFFERS_INDEX.contains(res)
    {
        return None;
    }
    UMA_BUFFERS.lock().unwrap().as_ref()?.live.get(&res).map(|&(p, n, _)| (p, n))
}

/// Where the live console buffers are in unified memory: (address, bytes).
pub(crate) fn console_buffer_ranges() -> Vec<(usize, usize)> {
    UMA_BUFFERS.lock().unwrap().as_ref().map_or_else(Vec::new, |st| st.live.values().map(|&(p, n, _)| (p, n)).collect())
}

/// Non-blocking query for remaining bytes from guest UMA VA `va` to the end of the tightest
/// live console-tracked buffer covering `va` in `UMA_BUFFERS`. Strictly queries guest-owned
/// UMA buffers (never non-UMA PC buffers from `live_pc_buffer_room`). Returns `None` if no
/// live console buffer contains `va` or if `UMA_BUFFERS` is contended.
pub(in crate::hle::d3d12x) fn console_buffer_room_at_va(va: u64) -> Option<u64> {
    let va = usize::try_from(va).ok()?;
    if va == 0 || UMA_BUFFERS_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let mut g = UMA_BUFFERS.try_lock().ok()?;
    let st = g.as_mut()?;
    if st.live.is_empty() {
        return None;
    }
    st.ensure_live_index();
    st.live_index.room_at(va)
}

/// Number of live console buffers in unified memory.
pub fn console_buffers() -> usize {
    UMA_BUFFERS.lock().unwrap().as_ref().map_or(0, |st| st.live.len())
}

/// Non-blocking check whether any live or pending-`late_release` console buffer in unified memory
/// overlaps `[va, va + bytes)`. Returns `None` if `UMA_BUFFERS` is contended so callers can fall
/// back conservatively without waiting.
pub(in crate::hle::d3d12x) fn try_any_console_buffer_overlaps_va(va: usize, bytes: usize) -> Option<bool> {
    if bytes == 0 {
        return Some(false);
    }
    let end = va.saturating_add(bytes);
    let mut g = UMA_BUFFERS.try_lock().ok()?;
    let overlaps = g.as_mut().is_some_and(|st| st.any_overlap(va, end, 0));
    Some(overlaps)
}

/// Non-blocking check whether any live console buffer other than `exclude` — or any released
/// console buffer still pending in `late_release` — overlaps `[va, va + bytes)`.
/// Returns `None` if `UMA_BUFFERS` is contended.
pub(in crate::hle::d3d12x) fn try_any_other_console_buffer_overlaps_va(
    va: usize,
    bytes: usize,
    exclude: usize,
) -> Option<bool> {
    if bytes == 0 {
        return Some(false);
    }
    let end = va.saturating_add(bytes);
    let mut g = UMA_BUFFERS.try_lock().ok()?;
    let overlaps = g.as_mut().is_some_and(|st| st.any_overlap(va, end, exclude));
    Some(overlaps)
}

/// Non-blocking lookup of console buffers overlapping `[va, va + bytes)`:
/// - `None`: `UMA_BUFFERS` lock contended (caller fails closed to global `UAV(NULL)`).
/// - `Some(UniqueConsoleBuffer::None)`: zero live or pending-`late_release` buffers overlap.
/// - `Some(UniqueConsoleBuffer::Unique(res))`: exactly one live buffer overlaps (and zero
///   `late_release` buffers overlap), cloned to a strong `ID3D12Resource` **while holding
///   `UMA_BUFFERS`** (serialized against `res_release`'s `lock_uma_buffer_lifetime`).
/// - `Some(UniqueConsoleBuffer::Ambiguous)`: multiple live buffers overlap, a pending-`late_release`
///   buffer overlaps, or COM borrow failed (caller fails closed to global `UAV(NULL)`).
pub(in crate::hle::d3d12x) unsafe fn try_unique_console_buffer_at_va(
    va: usize,
    bytes: usize,
) -> Option<UniqueConsoleBuffer> {
    if bytes == 0 {
        return Some(UniqueConsoleBuffer::None);
    }
    let end = va.saturating_add(bytes);
    let mut g = UMA_BUFFERS.try_lock().ok()?;
    let Some(st) = g.as_mut() else {
        return Some(UniqueConsoleBuffer::None);
    };
    if !st.late_release.is_empty() {
        st.ensure_late_index();
        if st.late_index.any_overlap(va, end, 0) {
            return Some(UniqueConsoleBuffer::Ambiguous);
        }
    }
    if st.live.is_empty() {
        return Some(UniqueConsoleBuffer::None);
    }
    st.ensure_live_index();
    match st.live_index.unique_overlap(va, end) {
        Err(()) => Some(UniqueConsoleBuffer::Ambiguous),
        Ok(None) => Some(UniqueConsoleBuffer::None),
        Ok(Some(res)) => {
            let p = res as *mut c_void;
            // SAFETY: `UMA_BUFFERS` is held across both this `AddRef` and `res_release`'s
            // `lock_uma_buffer_lifetime` refcount decrement + removal, so `res` has refcount >= 1
            // and cannot be destroyed concurrently. `AddRef` is native (no UCL locks).
            match ID3D12Resource::from_raw_borrowed(&p).cloned() {
                Some(strong) => Some(UniqueConsoleBuffer::Unique(strong)),
                None => Some(UniqueConsoleBuffer::Ambiguous),
            }
        }
    }
}
pub(super) static UMA_ERROR: Mutex<String> = Mutex::new(String::new());

/// GPU virtual address of the unified memory buffer of window 0 (0: not available).
pub fn uma_gpu_va() -> u64 {
    uma_window_vas().first().copied().unwrap_or(0)
}

/// GPU virtual addresses of the UMA window buffers (`u2`, `u3`.. of the shader ABI).
pub fn uma_window_vas() -> Vec<u64> {
    UMA_BUFFER.lock().map(|g| g.iter().map(|b| b.1).collect()).unwrap_or_default()
}

/// the windows' addresses again, for what asks for every draw and dispatch (0: no such window);
/// one for each window of the widest layout (16: a GPU view at window 8 or past had no PC address)
pub(super) static UMA_WINDOW_VAS: [AtomicU64; crate::gpu::uma::MAX_HEAP_WINDOWS] = [const { AtomicU64::new(0) }; crate::gpu::uma::MAX_HEAP_WINDOWS];
/// Lock-free mirror of `UMA_BUFFER[k].0` (raw `ID3D12Resource*`, pinned for process lifetime) for
/// hot-path barrier/indirect lookups without acquiring `UMA_BUFFER`.
static UMA_WINDOW_RAWS: [AtomicUsize; crate::gpu::uma::MAX_HEAP_WINDOWS] = [const { AtomicUsize::new(0) }; crate::gpu::uma::MAX_HEAP_WINDOWS];
/// how many there are
static UMA_WINDOWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `uma_window_vas()[k]`, without its lock (None when unmaterialized / 0).
pub(in crate::hle::d3d12x) fn uma_window_va(k: usize) -> Option<u64> {
    (k < UMA_WINDOWS.load(Ordering::Acquire))
        .then(|| UMA_WINDOW_VAS[k].load(Ordering::Acquire))
        .filter(|&va| va != 0)
}

/// `UMA_BUFFER[k].0` without acquiring `UMA_BUFFER` (None when unmaterialized / 0).
#[inline]
fn uma_window_raw(k: usize) -> Option<usize> {
    (k < UMA_WINDOWS.load(Ordering::Acquire))
        .then(|| UMA_WINDOW_RAWS[k].load(Ordering::Acquire))
        .filter(|&raw| raw != 0)
}

/// All currently materialized non-zero UMA window buffer raw pointers (`ID3D12Resource*`),
/// read lock-free without acquiring `UMA_BUFFER`.
#[inline]
pub(in crate::hle::d3d12x) fn uma_window_raws() -> ([usize; crate::gpu::uma::MAX_HEAP_WINDOWS], usize) {
    let mut out = [0usize; crate::gpu::uma::MAX_HEAP_WINDOWS];
    let n = UMA_WINDOWS.load(Ordering::Acquire).min(UMA_WINDOW_RAWS.len());
    let mut len = 0usize;
    for slot in &UMA_WINDOW_RAWS[..n] {
        let raw = slot.load(Ordering::Acquire);
        if raw != 0 {
            out[len] = raw;
            len += 1;
        }
    }
    (out, len)
}

fn set_uma_windows(bufs: Vec<(usize, u64)>) {
    UMA_WINDOWS.store(0, Ordering::Release);
    for (k, (raw_at, va_at)) in UMA_WINDOW_RAWS.iter().zip(UMA_WINDOW_VAS.iter()).enumerate() {
        let (raw, va) = bufs.get(k).copied().unwrap_or((0, 0));
        raw_at.store(raw, Ordering::Release);
        va_at.store(va, Ordering::Release);
    }
    UMA_WINDOWS.store(bufs.len().min(UMA_WINDOW_VAS.len()), Ordering::Release);
    *UMA_BUFFER.lock().unwrap() = bufs;
}

/// Publish a lazily materialized sparse/view window `k` into `UMA_BUFFER`, `UMA_WINDOW_RAWS`,
/// and `UMA_WINDOW_VAS`. Returns `false` if slot `k` is out of range or already populated (caller
/// releases `buf_raw`).
pub(in crate::hle::d3d12x) fn set_uma_window(k: usize, buf_raw: usize, va: u64) -> bool {
    let mut guard = UMA_BUFFER.lock().unwrap();
    let Some(slot) = guard.get_mut(k) else { return false };
    if slot.0 != 0 {
        return false;
    }
    *slot = (buf_raw, va);
    if let Some(at) = UMA_WINDOW_RAWS.get(k) {
        at.store(buf_raw, Ordering::Release);
    }
    if let Some(at) = UMA_WINDOW_VAS.get(k) {
        at.store(va, Ordering::Release);
    }
    true
}

/// The window buffer holding `len` bytes at UMA address `p`, and their offset in it. Not for a
/// view window: what the lists' memory operations write is read back to the CPU at its own
/// address (`sparse::readback_after_execute`), and a GPU view has no CPU memory there.
pub(in crate::hle::d3d12x) fn uma_window_buffer(p: usize, len: usize) -> Option<(usize, u64)> {
    let u = crate::gpu::uma::get()?;
    let k = u.window_of(p).filter(|&k| !u.is_view_window(k))?;
    let base = u.window(k).0;
    let size = u.buffer_size(k);
    if (p - base).checked_add(len).is_none_or(|end| end > size) {
        return None;
    }
    if let Some(raw) = uma_window_raw(k) {
        return Some((raw, (p - base) as u64));
    }
    let mut raw = UMA_BUFFER.lock().ok()?.get(k)?.0;
    if raw == 0 && u.is_sparse_window(k) && u.is_title_address(p) && unsafe { super::super::sparse::ensure_window(k) } {
        raw = uma_window_raw(k).unwrap_or_else(|| UMA_BUFFER.lock().ok().and_then(|g| g.get(k).map(|b| b.0)).unwrap_or(0));
    }
    (raw != 0).then_some((raw, (p - base) as u64))
}

/// `uma_window_buffer`, and a view window's buffer too: for a caller that hands the range to
/// the GPU only, or reads and writes it on the CPU at `gpu_view_demand::cpu` of the address (the CPU
/// cannot touch a GPU view), and that has asked for its tiles (`gpu_view_demand::want`).
pub(in crate::hle::d3d12x) fn uma_window_buffer_gpu(p: usize, len: usize) -> Option<(usize, u64)> {
    let u = crate::gpu::uma::get()?;
    let k = u.window_of(p)?;
    let base = u.window(k).0;
    let size = u.buffer_size(k);
    if (p - base).checked_add(len).is_none_or(|end| end > size) {
        warn_past_view_cap(u, k, p, len);
        return None;
    }
    if let Some(raw) = uma_window_raw(k) {
        return super::super::view_parts::ensure(p, len).then_some((raw, (p - base) as u64));
    }
    let mut raw = UMA_BUFFER.lock().ok()?.get(k)?.0;
    if raw == 0 && (u.is_sparse_window(k) || u.is_view_window(k)) && u.is_title_address(p) && unsafe { super::super::sparse::ensure_window(k) } {
        raw = uma_window_raw(k).unwrap_or_else(|| UMA_BUFFER.lock().ok().and_then(|g| g.get(k).map(|b| b.0)).unwrap_or(0));
    }
    (raw != 0 && super::super::view_parts::ensure(p, len)).then_some((raw, (p - base) as u64))
}

/// Say once per view window that the title used `[p, p + len)` past the window's capped buffer
/// (`UCL_VIEW_WINDOW_MB`): the GPU does not get those bytes.
fn warn_past_view_cap(u: &crate::gpu::uma::Uma, k: usize, p: usize, len: usize) {
    static WARNED: AtomicU32 = AtomicU32::new(0);
    let cap = u.buffer_size(k);
    let bit = 1u32 << k;
    if cap < crate::gpu::uma::WINDOW && u.is_view_window(k) && WARNED.fetch_or(bit, Ordering::AcqRel) & bit == 0 {
        crate::xlog_warn!(
            "D3D12.X: GPU-view range {p:#x} + {len:#x} (window {k} offset {} MiB) exceeds view buffer cap {} MiB (raise UCL_VIEW_WINDOW_MB)",
            (p - u.window(k).0) >> 20,
            cap >> 20
        );
    }
}

/// GPU virtual address of a UMA address (None: not in UMA or not open on the GPU).
pub fn uma_va_of(p: usize) -> Option<u64> {
    let u = crate::gpu::uma::get()?;
    let k = u.window_of(p)?;
    let base = u.window(k).0;
    let off = p - base;
    let buf_size = u.buffer_size(k);
    if off >= buf_size {
        warn_past_view_cap(u, k, p, 1);
        return None;
    }
    let w = uma_window_va(k).or_else(|| {
        ((u.is_sparse_window(k) || u.is_view_window(k)) && u.is_title_address(p) && unsafe { super::super::sparse::ensure_window(k) })
            .then(|| uma_window_va(k))
            .flatten()
    })?;
    super::super::view_parts::ensure(p, 1).then_some(w + off as u64)
}

/// What the start-up check of the coherent UMA windows found (`check_uma_import`): empty – not
/// run, "ok …", "off (UCL_UMA_CHECK=0)", or why the GPU does not see the CPU's writes.
pub(super) static UMA_IMPORT_CHECK: Mutex<String> = Mutex::new(String::new());

/// A word the CPU writes into each coherent window, read back by a GPU copy. The windows are
/// imported as heaps (`OpenExistingHeapFromAddress`), and a runtime that cannot import them may
/// still succeed with memory of its own: vkd3d-proton under a Wine without `userfaultfd` write
/// watches (#175). The GPU then reads zeros where the title wrote, and nothing else says so.
/// Off with `UCL_UMA_CHECK=0`.
unsafe fn check_uma_import(device: &ID3D12Device, u: &crate::gpu::uma::Uma, bufs: &[(usize, u64)]) -> Result<String, String> {
    let t0 = std::time::Instant::now();
    let wins: Vec<usize> = (0..bufs.len()).filter(|&k| u.is_committed_window(k) && bufs[k].0 != 0).collect();
    if wins.is_empty() {
        return Ok("no coherent window".into());
    }
    let queue: ID3D12CommandQueue = super::super::title_textures::own_work(|| {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
    })
    .map_err(|e| format!("check not run: queue: {e}"))?;
    let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| format!("check not run: allocator: {e}"))?;
    let list: ID3D12GraphicsCommandList =
        device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| format!("check not run: list: {e}"))?;
    let _marker_guard = super::super::submit_markers::UclListGuard::new(list.as_raw());
    super::super::submit_markers::begin_ucl_list(device, &list, "uma-check");
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| format!("check not run: fence: {e}"))?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 256,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut readback: Option<ID3D12Resource> = None;
    device
        .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback)
        .map_err(|e| format!("check not run: readback buffer: {e}"))?;
    let readback = readback.ok_or("check not run: readback buffer")?;
    // a block of the window's own (title data is not touched), one word per window
    let mut probes = Vec::new();
    for (i, &k) in wins.iter().take(64).enumerate() {
        let Some(p) = u.alloc_in(k, 4, 0) else { continue };
        let canary = 0x5843_4C00 | k as u32; // "UCL" + the window
        std::ptr::write_volatile(p as *mut u32, canary);
        if let Some(src) = ID3D12Resource::from_raw_borrowed(&(bufs[k].0 as *mut c_void)) {
            list.CopyBufferRegion(&readback, 4 * i as u64, src, (p as usize - u.window(k).0) as u64, 4);
        }
        probes.push((k, i, p as usize, canary));
    }
    let run = || -> Result<Vec<u32>, String> {
        super::super::submit_markers::close_ucl_list(&list, super::super::submit_markers::OpKind::Copy)
            .map_err(|e| format!("check not run: Close: {e}"))?;
        let cmd: ID3D12CommandList = list.cast().map_err(|e| e.to_string())?;
        native_queue_execute(&queue, &cmd);
        native_queue_signal(&queue, &fence, 1).map_err(|e| format!("check not run: Signal: {e}"))?;
        crate::gpu::fence::wait(&fence, 1, device, None, 2000).map_err(|e| format!("check not run: {e}"))?;
        let mut m = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut m)).map_err(|e| format!("check not run: Map: {e}"))?;
        let got = std::slice::from_raw_parts(m as *const u32, 64).to_vec();
        readback.Unmap(0, None);
        Ok(got)
    };
    let got = match run() {
        Ok(got) => got,
        Err(e) => {
            // The copy may still be running: what it uses stays (a few KiB, once). Released under
            // the GPU, vkd3d-proton frees it at once and the GPU faults (RADV: page faults, then a
            // ring timeout) – a slow first use of the imported window is enough to get here.
            std::mem::forget((queue, alloc, list, fence, readback));
            return Err(e);
        }
    };
    for &(_, _, p, _) in &probes {
        u.free(p);
    }
    let wrong: Vec<String> =
        probes.iter().filter(|&&(_, i, _, c)| got[i] != c).map(|&(k, i, _, c)| format!("window {k}: wrote {c:#x}, the GPU read {:#x}", got[i])).collect();
    if !wrong.is_empty() {
        return Err(format!(
            "the GPU does not see what the CPU writes to unified memory ({}): the host-memory import fell back to memory of its own (Wine without userfaultfd write watches?); shaders will read zeros or stale data where the title wrote",
            wrong.join("; ")
        ));
    }
    Ok(format!("ok, {} window(s), {} µs", probes.len(), t0.elapsed().as_micros()))
}

/// `UCL_UMA_SHADOW`: 1 = the committed windows get GPU copies without asking for a heap over
/// them (to try the path on a GPU that has `OpenExistingHeapFromAddress`), 0 = never.
fn shadow_choice() -> Option<bool> {
    std::env::var("UCL_UMA_SHADOW").ok().map(|v| v != "0")
}

pub(super) unsafe fn open_uma(device: &ID3D12Device, allow_driver_remap: bool) {
    let Some(u) = crate::gpu::uma::get() else {
        *UMA_ERROR.lock().unwrap() = "no UMA region".into();
        return;
    };
    let buffer = |size: usize, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let open = |k: usize| -> Result<Option<ID3D12Heap>, String> {
        if shadow_choice() == Some(true) {
            return Ok(None);
        }
        let dev3: ID3D12Device3 = device.cast().map_err(|e| format!("ID3D12Device3: {e}"))?;
        match dev3.OpenExistingHeapFromAddress::<ID3D12Heap>(u.window(k).0 as *const c_void) {
            Ok(heap) => Ok(Some(heap)),
            Err(e) if e.code() == windows::Win32::Foundation::E_NOTIMPL && shadow_choice() != Some(false) => {
                *UMA_ERROR.lock().unwrap() = format!("OpenExistingHeapFromAddress (window {k}): {e}");
                Ok(None)
            }
            Err(e) => Err(format!("OpenExistingHeapFromAddress (window {k}): {e}")),
        }
    };
    let shadow = |k: usize| -> Result<ID3D12Heap, String> {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: u.window(k).1 as u64,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        super::super::title_textures::own_work(|| device.CreateHeap(&desc, &mut heap)).map_err(|e| format!("CreateHeap (window {k}, {} MB of video memory): {e}", u.window(k).1 >> 20))?;
        let heap = heap.ok_or_else(|| "CreateHeap".to_string())?;
        super::super::residency_priority::set_heap(
            device,
            &heap,
            super::super::residency_priority::ResidencyTier::High,
        );
        Ok(heap)
    };
    let sample_dxgi = || {
        let (l, nl) = super::super::memory_report::video_memory(device.as_raw());
        (l.map(|s| s.usage), nl.map(|s| s.usage))
    };
    let n = u.shader_windows();
    let mut bufs: Vec<(usize, u64)> = vec![(0, 0); n];
    let mut heaps: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); n];
    let mut shadows: Vec<(usize, ID3D12Resource)> = Vec::new();
    let (mut uma_non_local, mut uma_local) = (0u64, 0u64);
    for k in 0..n {
        if !u.is_committed_window(k) {
            continue;
        }
        // on NVIDIA the window becomes a driver CUSTOM write-back L0 heap at its own address: the
        // GPU's loads and atomics on imported pages are an order of magnitude slower (`uma_driver`)
        if allow_driver_remap && shadow_choice() != Some(true) && super::super::uma_driver::wanted(device) {
            let (base, size) = u.window(k);
            let (bl, bnl) = sample_dxgi();
            match super::super::uma_driver::remake_window(device, base, size, u.committed_window() == Some(k)) {
                Ok(remade) => {
                    u.set_driver_window(k);
                    let (al, anl) = sample_dxgi();
                    let l0 = remade.watched_regions.as_ref().map_or(size, |segs| segs.iter().map(|&(_, l)| l).sum()) as u64;
                    let l1 = (size as u64).saturating_sub(l0);
                    let (dnl, dl) = super::super::memory_report::classify_uma_dxgi_charge(
                        size as u64, bl, bnl, al, anl,
                    );
                    if l1 > 0 && (dnl > 0 || dl > 0) {
                        uma_non_local = uma_non_local.saturating_add(l0);
                        uma_local = uma_local.saturating_add(l1);
                    } else {
                        uma_non_local = uma_non_local.saturating_add(dnl);
                        uma_local = uma_local.saturating_add(dl);
                    }
                    if let Some(segs) = remade.watched_regions {
                        crate::gpu::uma::set_driver_watch_segments(k, segs);
                    }
                    bufs[k] = (remade.buf_raw, remade.gpu_va);
                    heaps[k] = remade.heaps;
                    continue;
                }
                Err(e) => crate::xlog_warn!("D3D12.X: coherent window {k} stays imported: {e}"),
            }
        }
        let (bl, bnl) = sample_dxgi();
        let made = open(k).and_then(|heap| {
            let shadowed = heap.is_none();
            let heap = match heap {
                Some(h) => h,
                None => shadow(k)?,
            };
            let flags = if shadowed { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER };
            let mut buf: Option<ID3D12Resource> = None;
            device.CreatePlacedResource(&heap, 0, &buffer(u.window(k).1, flags), D3D12_RESOURCE_STATE_COMMON, None, &mut buf).map_err(|e| format!("CreatePlacedResource: {e}"))?;
            let buf = buf.ok_or("CreatePlacedResource")?;
            if shadowed {
                shadows.push((k, buf.clone()));
            }
            let va = buf.GetGPUVirtualAddress();
            Ok((buf.into_raw() as usize, va, heap.into_raw() as usize, shadowed))
        });
        match made {
            Ok((buf_raw, va, heap_raw, shadowed)) => {
                bufs[k] = (buf_raw, va);
                heaps[k] = vec![(0, u.window(k).1, heap_raw)];
                if !shadowed {
                    let (al, anl) = sample_dxgi();
                    let (dnl, dl) = super::super::memory_report::classify_uma_dxgi_charge(
                        u.window(k).1 as u64, bl, bnl, al, anl,
                    );
                    uma_non_local = uma_non_local.saturating_add(dnl);
                    uma_local = uma_local.saturating_add(dl);
                    crate::hle::kernelx::window_use::watched::imported(u.window(k).0, u.window(k).1);
                }
            }
            Err(e) => {
                crate::xlog_warn!("D3D12.X: UMA not available to the GPU: {e}");
                *UMA_ERROR.lock().unwrap() = e;
                return;
            }
        }
    }
    crate::xlog_info!(
        "D3D12.X: UMA DXGI charge measured: local={} MB, non_local={} MB (of {} MB coherent)",
        uma_local >> 20,
        uma_non_local >> 20,
        u.size() >> 20
    );
    let check = if !shadows.is_empty() {
        Ok("not run: the coherent window has a copy in video memory (no host-memory heaps on this D3D12)".into())
    } else if std::env::var("UCL_UMA_CHECK").is_ok_and(|v| v == "0") {
        Ok("off (UCL_UMA_CHECK=0)".into())
    } else {
        check_uma_import(device, u, &bufs)
    };
    match &check {
        Ok(s) => crate::xlog_info!("D3D12.X: UMA import check: {s}"),
        Err(e) => crate::xlog_error!("D3D12.X: UMA import check: {e}"),
    }
    *UMA_IMPORT_CHECK.lock().unwrap() = check.unwrap_or_else(|e| e);
    let sparse = super::super::sparse::init(device);
    for (k, buf_raw, va) in &sparse {
        if let Some(slot) = bufs.get_mut(*k) {
            *slot = (*buf_raw, *va);
        }
    }
    let w0_va = bufs.first().map_or(0, |b| b.1);
    crate::xlog_info!(
        "D3D12.X: UMA opened ({} sparse VRAM window(s), {} MB coherent window), window 0 buffer at VA {:#x}",
        sparse.len(),
        u.size() >> 20,
        w0_va
    );
    *UMA_HEAPS.lock().unwrap() = heaps;
    *UMA_DXGI_BYTES.lock().unwrap() = (device.as_raw() as usize, uma_non_local, uma_local);
    for (k, buf) in &shadows {
        let (base, size) = u.window(*k);
        u.set_shadowed();
        if super::super::sparse::shadow_window(device, base, size, buf) {
            crate::xlog_warn!(
                "D3D12.X: UMA window {k} is not shared with the GPU ({}) \u{2013} {} MB of video memory at VA {:#x} stand for it: CPU writes are uploaded before each submit, GPU writes read back on Map and after the lists' memory writes",
                match shadow_choice() {
                    Some(true) => "UCL_UMA_SHADOW=1",
                    _ => "OpenExistingHeapFromAddress is not implemented",
                },
                size >> 20,
                bufs[*k].1
            );
        } else {
            crate::xlog_warn!("D3D12.X: UMA window {k} is not shared with the GPU and its copy in video memory is not kept in step");
        }
    }
    // shaders take the windows from the shared descriptor heap (`pso::heap_windows`)
    if n > 1 && crate::gpu::recomp::pso::heap_windows() {
        let views: Vec<(usize, usize)> = bufs
            .iter()
            .enumerate()
            .map(|(k, b)| {
                if b.0 == 0 && super::super::sparse::is_lazy_window(u, k) {
                    (0, 0)
                } else {
                    (b.0, u.buffer_size(k))
                }
            })
            .collect();
        if super::super::console_heap::set_window_views(device, &views) {
            crate::xlog_info!("D3D12.X: memory windows from the shared descriptor heap (no per-access switch)");
        }
    }
    set_uma_windows(bufs);
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;

    #[test]
    fn va_overlap_index_matches_linear_scan_across_edge_cases() {
        // Includes disjoint, touching, identical-base, nested-large, and partial-overlap ranges.
        let items: Vec<(usize, usize, usize)> = vec![
            (0x1000, 0x4000, 1), // [0x1000, 0x5000) big enclosing
            (0x2000, 0x0100, 2), // [0x2000, 0x2100) nested inside 1
            (0x5000, 0x1000, 3), // [0x5000, 0x6000) touching 1's end (disjoint from 1)
            (0x6000, 0x1000, 4), // [0x6000, 0x7000) same-VA pair with 5
            (0x6000, 0x0800, 5), // [0x6000, 0x6800) same-VA pair with 4
            (0x9000, 0x2000, 6), // [0x9000, 0xB000) isolated
            (0xC000, 0x0000, 7), // zero-length ignored
        ];
        let mut idx = VaOverlapIndex::default();
        idx.mark_dirty();
        idx.rebuild_from(items.iter().copied());

        let linear_any = |va: usize, end: usize, ex: usize| -> bool {
            items
                .iter()
                .any(|&(p, n, r)| r != ex && n > 0 && p < end && p.saturating_add(n) > va)
        };
        let linear_unique = |va: usize, end: usize| -> Result<Option<usize>, ()> {
            let mut found = None;
            for &(p, n, r) in &items {
                if n > 0 && p < end && p.saturating_add(n) > va {
                    if found.is_some() {
                        return Err(());
                    }
                    found = Some(r);
                }
            }
            Ok(found)
        };

        let probes = [
            (0x0000, 0x1000),
            (0x0800, 0x1001),
            (0x1000, 0x5000),
            (0x2000, 0x2100),
            (0x3000, 0x3100),
            (0x4FFF, 0x5001),
            (0x5000, 0x6000),
            (0x6000, 0x6800),
            (0x6800, 0x7000),
            (0x7000, 0x9000),
            (0x9000, 0xB000),
            (0xAFFF, 0xC100),
            (0xC000, 0xC100),
        ];
        for (va, end) in probes {
            for ex in [0usize, 1, 2, 3, 4, 5, 6, 99] {
                assert_eq!(
                    idx.any_overlap(va, end, ex),
                    linear_any(va, end, ex),
                    "any_overlap mismatch for [{va:#x}, {end:#x}) exclude={ex}"
                );
            }
            assert_eq!(
                idx.unique_overlap(va, end),
                linear_unique(va, end),
                "unique_overlap mismatch for [{va:#x}, {end:#x})"
            );
        }
    }

    #[test]
    fn uma_buffers_state_fail_closed_on_late_release_and_fast_rejects_non_console() {
        let mut st = UmaBuffersState::default();
        st.live.insert(0xAA01, (0x8_0000_1000, 0x1000, false));
        st.live.insert(0xAA02, (0x8_0000_4000, 0x1000, false));
        st.live_index.mark_dirty();
        assert!(!st.any_overlap(0x8_0000_1000, 0x8_0000_2000, 0xAA01));
        assert!(st.any_overlap(0x8_0000_1000, 0x8_0000_2000, 0));

        // Even if the same raw handle is present in `late_release`, `any_overlap` fails closed.
        st.late_release.insert(0xAA01, (0x8_0000_1000, 0x1000));
        st.late_index.mark_dirty();
        assert!(st.any_overlap(0x8_0000_1000, 0x8_0000_2000, 0xAA01));

        // Non-console pointers fast-reject cleanly without locking.
        assert_eq!(console_buffer(0), None);
        assert_eq!(console_buffer(0xDEAD_B0FF), None);
    }

    #[test]
    fn try_overlap_probes_fail_closed_during_last_live_to_late_release_handoff() {
        // Regression test for Codex #1760: while `take_uma_buffer_locked` holds `UMA_BUFFERS`
        // between removing the last live buffer (`UMA_BUFFERS_COUNT = 0`) and recording it in
        // `late_release` (`LATE_RELEASE_UMA_BUFFERS_COUNT = 1`), concurrent `try_*` probes with
        // `bytes > 0` MUST see lock contention (`None`), never a lock-free false negative.
        let test_res = 0x7FFE_A110usize;
        let test_va = 0x7100_0000_1000usize;
        let test_len = 0x1000usize;

        struct Cleanup(usize);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                remove_test_uma_buffer(self.0);
            }
        }
        let _cleanup = Cleanup(test_res);

        // Wait briefly for any concurrent test in this binary to leave `UMA_BUFFERS` empty so we
        // observe the exact `(live=0, late=0)` mid-handoff atomic counts without perturbing any
        // other test's entries.
        let mut g = loop {
            let guard = UMA_BUFFERS.lock().unwrap();
            let empty = guard
                .as_ref()
                .is_none_or(|st| st.live.is_empty() && st.late_release.is_empty());
            if empty {
                break guard;
            }
            drop(guard);
            std::thread::yield_now();
        };

        // Insert `test_res` as the sole live buffer, then perform Step 1 of
        // `take_uma_buffer_locked` (remove from `live` -> `UMA_BUFFERS_COUNT = 0` while
        // `LATE_RELEASE_UMA_BUFFERS_COUNT` is still `0`) while holding `UMA_BUFFERS`.
        let st = g.get_or_insert_with(UmaBuffersState::default);
        st.live.insert(test_res, (test_va, test_len, false));
        st.live_index.mark_dirty();
        UMA_BUFFERS_INDEX.insert(test_res, ());
        UMA_BUFFERS_COUNT.store(st.live.len(), Ordering::Release);

        let gone = st.live.remove(&test_res);
        assert!(gone.is_some());
        st.live_index.mark_dirty();
        UMA_BUFFERS_INDEX.remove(test_res);
        UMA_BUFFERS_COUNT.store(st.live.len(), Ordering::Release);
        assert_eq!(UMA_BUFFERS_COUNT.load(Ordering::Acquire), 0);
        assert_eq!(LATE_RELEASE_UMA_BUFFERS_COUNT.load(Ordering::Acquire), 0);

        // While `UMA_BUFFERS` is held across the `(0, 0)` handoff window, another thread MUST get
        // `None` (contended -> fail closed) from all three `try_*` overlap probes.
        let (any_res, other_res, unique_is_none) = std::thread::scope(|s| {
            s.spawn(|| {
                let a = try_any_console_buffer_overlaps_va(test_va + 64, 16);
                let b = try_any_other_console_buffer_overlaps_va(test_va + 64, 16, test_res);
                let c = unsafe { try_unique_console_buffer_at_va(test_va + 64, 16) }.is_none();
                (a, b, c)
            })
            .join()
            .unwrap()
        });
        assert_eq!(any_res, None, "try_any_console_buffer_overlaps_va must return None while locked");
        assert_eq!(other_res, None, "try_any_other_console_buffer_overlaps_va must return None while locked");
        assert!(unique_is_none, "try_unique_console_buffer_at_va must return None while locked");

        // Complete Step 2 of `take_uma_buffer_locked`: record in `late_release` before unlocking.
        let (p, bytes, _) = gone.unwrap();
        st.late_release.insert(test_res, (p, bytes));
        st.late_index.mark_dirty();
        LATE_RELEASE_UMA_BUFFERS_COUNT.store(st.late_release.len(), Ordering::Release);
        drop(g);

        // Once unlocked, all three probes observe the `late_release` overlap conservatively.
        let retry_bool = |f: &dyn Fn() -> Option<bool>| -> bool {
            for _ in 0..256 {
                if let Some(v) = f() {
                    return v;
                }
                std::thread::yield_now();
            }
            panic!("UMA_BUFFERS remained contended");
        };
        assert!(retry_bool(&|| try_any_console_buffer_overlaps_va(test_va + 64, 16)));
        assert!(retry_bool(&|| try_any_other_console_buffer_overlaps_va(test_va + 64, 16, test_res)));
        let unique = (0..256)
            .find_map(|_| {
                let r = unsafe { try_unique_console_buffer_at_va(test_va + 64, 16) };
                if r.is_none() {
                    std::thread::yield_now();
                }
                r
            })
            .expect("UMA_BUFFERS remained contended");
        assert!(matches!(unique, UniqueConsoleBuffer::Ambiguous));
    }

    #[test]
    fn va_overlap_index_room_at_returns_tightest_console_buffer_room() {
        let mut idx = VaOverlapIndex::default();
        assert_eq!(idx.room_at(0x1000), None);

        idx.rebuild_from(
            [
                (0x1_0000usize, 0x4_0000usize, 1usize), // [0x10000, 0x50000) len 256 KiB
                (0x2_0000usize, 0x1_0000usize, 2usize), // [0x20000, 0x30000) len 64 KiB (nested)
                (0x8_0000usize, 0x2_0000usize, 3usize), // [0x80000, 0xA0000) len 128 KiB
            ]
            .into_iter(),
        );

        assert_eq!(idx.room_at(0x0_FFFF), None);
        assert_eq!(idx.room_at(0x1_0000), Some(0x4_0000));
        assert_eq!(idx.room_at(0x1_8000), Some(0x3_8000));
        // Inside nested sub-buffer: tightest enclosing console buffer wins.
        assert_eq!(idx.room_at(0x2_0000), Some(0x1_0000));
        assert_eq!(idx.room_at(0x2_4000), Some(0x0_C000));
        // Past nested sub-buffer end: falls back to outer buffer.
        assert_eq!(idx.room_at(0x3_0000), Some(0x2_0000));
        // Exclusive end boundary of outer buffer.
        assert_eq!(idx.room_at(0x5_0000), None);
        assert_eq!(idx.room_at(0x7_FFFF), None);
        assert_eq!(idx.room_at(0x8_1000), Some(0x1_F000));
        assert_eq!(idx.room_at(0xA_0000), None);
    }
}

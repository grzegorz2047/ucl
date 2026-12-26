//! Sparse telemetry and diagnostics: `LookSample`, lock-split/tile/view/unsent/holder stats, and tile state snapshots.

use super::*;

/// The mapped tiles of the windows' own (not GPU views), and how many of them hold video memory
/// no CPU write was ever sent to: every committed page still has no `sent` hashes. Such a tile
/// holds zeros unless the GPU wrote to it.
pub(super) fn never_sent(mapped: &FxHashMap<usize, TileEntry>) -> (usize, usize) {
    let (mut own, mut unsent) = (0, 0);
    for e in mapped.values().filter(|e| e.src == 0 && e.pool != LAZY) {
        own += 1;
        if e.sent.iter().all(|p| p.is_none()) {
            unsent += 1;
        }
    }
    (own, unsent)
}

/// Breakdown of mapped own sparse tiles (`UCL_ACTIVITY=1` telemetry): separates tiles that never
/// received CPU bytes into pinned (placed buffers), tracked GPU writes, aliased tiles, and truly
/// untouched tiles so lazy-commit viability on Tier-1 can be measured before enabling it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct UnsentBreakdown {
    pub(super) own: usize,
    pub(super) cpu_written: usize,
    pub(super) unsent: usize,
    pub(super) unsent_untouched: usize,
    pub(super) unsent_pinned: usize,
    pub(super) unsent_gpu_written: usize,
    pub(super) unsent_aliased: usize,
    pub(super) listed_lazy: usize,
}

pub(super) fn unsent_breakdown(
    mapped: &FxHashMap<usize, TileEntry>,
    pinned: &FxHashMap<(u32, u32), u32>,
    aliased: &FxHashMap<(u32, u32), FxHashSet<usize>>,
) -> UnsentBreakdown {
    let mut b = UnsentBreakdown::default();
    for e in mapped.values().filter(|e| e.src == 0) {
        if e.pool == LAZY {
            b.listed_lazy += 1;
            continue;
        }
        b.own += 1;
        if e.sent.iter().any(|p| p.is_some()) {
            b.cpu_written += 1;
            continue;
        }
        b.unsent += 1;
        let is_pinned = pinned.contains_key(&e.pool);
        let is_gpu = e.gpu_written;
        let is_aliased = aliased.contains_key(&e.pool);
        if is_pinned {
            b.unsent_pinned += 1;
        }
        if is_gpu {
            b.unsent_gpu_written += 1;
        }
        if is_aliased {
            b.unsent_aliased += 1;
        }
        if !is_pinned && !is_gpu && !is_aliased {
            b.unsent_untouched += 1;
        }
    }
    b
}

impl UnsentBreakdown {
    pub(super) fn format_line(&self, mirrored: usize, dropped: u64) -> String {
        let mb = |t: usize| (t * TILE) >> 20;
        format!(
            "sparse tile activity: own {} ({} MB): cpu-written {} ({} MB), unsent {} ({} MB) [untouched {} ({} MB), pinned {} ({} MB), gpu-written {} ({} MB), aliased {} ({} MB)]; lazy {} ({} MB), mirrored {} ({} MB), dropped {}",
            self.own,
            mb(self.own),
            self.cpu_written,
            mb(self.cpu_written),
            self.unsent,
            mb(self.unsent),
            self.unsent_untouched,
            mb(self.unsent_untouched),
            self.unsent_pinned,
            mb(self.unsent_pinned),
            self.unsent_gpu_written,
            mb(self.unsent_gpu_written),
            self.unsent_aliased,
            mb(self.unsent_aliased),
            self.listed_lazy,
            mb(self.listed_lazy),
            mirrored,
            mb(mirrored),
            dropped,
        )
    }
}

/// For each sparse or GPU-view window base, count mapped tiles inside `[base, base + WINDOW)`
/// and compute the highest mapped end offset (`tile - base + TILE`).
pub(super) fn window_mapped_extents_bases(
    bases: &[usize],
    mapped_keys: impl Iterator<Item = usize>,
) -> Vec<(usize, usize, usize)> {
    let mut out: Vec<(usize, usize, usize)> = bases.iter().map(|&b| (b, 0usize, 0usize)).collect();
    for addr in mapped_keys {
        for &mut (base, ref mut count, ref mut max_end) in &mut out {
            if let Some(off) = addr.checked_sub(base) {
                if off < crate::gpu::uma::WINDOW {
                    *count += 1;
                    let end = off.saturating_add(TILE);
                    if end > *max_end {
                        *max_end = end;
                    }
                    break;
                }
            }
        }
    }
    out
}

pub(super) fn window_mapped_extents(
    windows: &[(usize, ID3D12Resource)],
    mapped_keys: impl Iterator<Item = usize>,
) -> Vec<(usize, usize, usize)> {
    let bases: Vec<usize> = windows.iter().map(|&(b, _)| b).collect();
    window_mapped_extents_bases(&bases, mapped_keys)
}

pub(super) const LOOK_FIELDS: usize = 41;
const ACTIVE_US: usize = 0;
const REFRESH_WAIT_US: usize = 1;
const WATCH_US: usize = 2;
pub(super) const PAGES: usize = 3;
const LOOKS: usize = 4;
const WATCHED: usize = 5;
const RANGES: usize = 6;
pub(super) const QUEUE_WAIT_US: usize = 7;
pub(super) const MAINTENANCE_US: usize = 8;
pub(super) const SCAN_US: usize = 9;
pub(super) const UPLOAD_US: usize = 10;
pub(super) const RUNS: usize = 11;
pub(super) const TRANSFER_BYTES: usize = 12;
pub(super) const UPLOAD_WAIT_US: usize = 13;
pub(super) const SUBMIT_GATE_WAIT_US: usize = 14;
pub(super) const SUBMIT_GATE_HOLD_US: usize = 15;
pub(super) const READBACK_GATE_WAIT_US: usize = 16;
pub(super) const READBACK_GATE_HOLD_US: usize = 17;
pub(super) const READBACK_GATE_RELEASED_US: usize = 18;
pub(super) const TEXTURE_SELECT_WAIT_US: usize = 19;
const TEXTURE_SELECT_HOLD_US: usize = 20;
const TEXTURES_VISITED: usize = 21;
const TEXTURE_DIRTY_TESTS: usize = 22;
const TEXTURE_MATCHES: usize = 23;
pub(super) const TEXTURES_RETAINED: usize = 24;
pub(super) const VRAM_GATE_WAIT_US: usize = 25;
const VRAM_DEVICE_US: usize = 26;
const VRAM_UNMAP_POLL_US: usize = 27;
const VRAM_STATE_US: usize = 28;
const VRAM_QUEUE_WAIT_US: usize = 29;
const VRAM_RETIREMENT_US: usize = 30;
const VRAM_DEVICE_CACHE_HITS: usize = 31;
const VRAM_DEVICE_QUERIES: usize = 32;
const VRAM_CALLS: usize = 33;
const VRAM_MAPPING_WAITS: usize = 34;
const VRAM_RECLAIM_PASSES: usize = 35;
pub(super) const VRAM_RETIREMENT_PASSES: usize = 36;
const RECHECK_RANGES_US: usize = 37;
const MIRRORS_US: usize = 38;
const TEXTURE_UPLOAD_US: usize = 39;
const OWN_UPLOADS_WAIT_US: usize = 40;

/// time spent and pages found by the write-watch scans (`refresh_once`), for the timing line
pub(super) static WATCH: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// [lock wait, chunk scan, upload] in µs, runs uploaded
pub(super) static PHASES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Microseconds so far in [looks for CPU writes, waits for the state lock, chunk scans, uploads].
pub fn timing_totals() -> [u64; 4] {
    [WATCH[0].load(Ordering::Relaxed), PHASES[0].load(Ordering::Relaxed), PHASES[1].load(Ordering::Relaxed), PHASES[2].load(Ordering::Relaxed)]
}

pub fn note_watch(t: std::time::Duration, pages: usize) {
    WATCH[0].fetch_add(t.as_micros() as u64, Ordering::Relaxed);
    WATCH[1].fetch_add(pages as u64, Ordering::Relaxed);
}

/// One complete `UCL_ACTIVITY` look. It is built without shared updates, then published once so
/// the reporting thread cannot split one look across adjacent intervals.
pub(in crate::hle::d3d12x) struct LookSample(pub(super) [u64; LOOK_FIELDS]);

impl Default for LookSample {
    fn default() -> Self {
        Self([0; LOOK_FIELDS])
    }
}

impl LookSample {
    pub(in crate::hle::d3d12x) fn add(&mut self, field: usize, value: u64) {
        self.0[field] = self.0[field].wrapping_add(value);
    }

    pub(in crate::hle::d3d12x) fn add_time(&mut self, field: usize, value: std::time::Duration) {
        self.add(field, value.as_micros() as u64);
    }
}

/// Cumulative complete looks. Disabled title submission never locks or updates this mutex.
static LOOK: Mutex<[u64; LOOK_FIELDS]> = Mutex::new([0; LOOK_FIELDS]);

pub(super) fn merge_look(total: &mut [u64; LOOK_FIELDS], sample: [u64; LOOK_FIELDS]) {
    for (total, value) in total.iter_mut().zip(sample) {
        *total = total.wrapping_add(value);
    }
}

pub(super) fn add_gate_times(sample: &mut [u64; LOOK_FIELDS], wait: usize, hold: usize, released: Option<usize>, times: UploadGateTimes) {
    sample[wait] = sample[wait].wrapping_add(times.wait_us);
    sample[hold] = sample[hold].wrapping_add(times.hold_us);
    if let Some(released) = released {
        sample[released] = sample[released].wrapping_add(times.released_us);
    }
}

pub(super) fn note_readback_gate(times: UploadGateTimes) {
    let mut total = LOOK.lock().unwrap();
    add_gate_times(
        &mut total, READBACK_GATE_WAIT_US, READBACK_GATE_HOLD_US, Some(READBACK_GATE_RELEASED_US), times,
    );
}

/// `UCL_ACTIVITY`: a look's write-watch time and sizes, into its sample (nv's `note_watch` feeds
/// `timing_totals`).
pub(in crate::hle::d3d12x) fn note_watch_sample(sample: &mut LookSample, t: std::time::Duration, pages: usize, watched: usize, ranges: usize) {
    sample.add_time(WATCH_US, t);
    sample.add(PAGES, pages as u64);
    sample.add(WATCHED, watched as u64);
    sample.add(RANGES, ranges as u64);
}

pub(in crate::hle::d3d12x) fn note_texture_selection(
    sample: &mut LookSample,
    wait: std::time::Duration,
    hold: std::time::Duration,
    visited: usize,
    dirty_tests: usize,
    matches: usize,
    retained: usize,
) {
    sample.add_time(TEXTURE_SELECT_WAIT_US, wait);
    sample.add_time(TEXTURE_SELECT_HOLD_US, hold);
    sample.add(TEXTURES_VISITED, visited as u64);
    sample.add(TEXTURE_DIRTY_TESTS, dirty_tests as u64);
    sample.add(TEXTURE_MATCHES, matches as u64);
    sample.add(TEXTURES_RETAINED, retained as u64);
}

pub(super) fn note_vram_before_execute(sample: &mut LookSample, timing: super::super::vram::BeforeExecuteTiming) {
    sample.add_time(VRAM_GATE_WAIT_US, timing.gate_wait);
    sample.add_time(VRAM_DEVICE_US, timing.device);
    sample.add_time(VRAM_UNMAP_POLL_US, timing.unmap_poll);
    sample.add_time(VRAM_STATE_US, timing.state);
    sample.add_time(VRAM_QUEUE_WAIT_US, timing.queue_wait);
    sample.add_time(VRAM_RETIREMENT_US, timing.retirement);
    sample.add(VRAM_DEVICE_CACHE_HITS, timing.device_cache_hits as u64);
    sample.add(VRAM_DEVICE_QUERIES, timing.device_queries as u64);
    sample.add(VRAM_CALLS, timing.calls as u64);
    sample.add(VRAM_MAPPING_WAITS, timing.mapping_waits as u64);
    sample.add(VRAM_RECLAIM_PASSES, timing.reclaim_passes as u64);
    sample.add(VRAM_RETIREMENT_PASSES, timing.retirement_passes as u64);
}

pub(in crate::hle::d3d12x) fn note_look_recheck_ranges(sample: &mut LookSample, t: std::time::Duration) {
    sample.add_time(RECHECK_RANGES_US, t);
}

pub(in crate::hle::d3d12x) fn note_look_mirrors(sample: &mut LookSample, t: std::time::Duration) {
    sample.add_time(MIRRORS_US, t);
}

pub(in crate::hle::d3d12x) fn note_look_texture_upload(sample: &mut LookSample, t: std::time::Duration) {
    sample.add_time(TEXTURE_UPLOAD_US, t);
}

pub(in crate::hle::d3d12x) fn note_look_own_uploads_wait(sample: &mut LookSample, t: std::time::Duration) {
    sample.add_time(OWN_UPLOADS_WAIT_US, t);
}

/// `UCL_ACTIVITY`: one complete look, published (nv's `note_look` marks the look for
/// `UCL_LOOK_STATS=2`).
pub(in crate::hle::d3d12x) fn note_look_sample(mut sample: LookSample, active: std::time::Duration, refresh_wait: std::time::Duration) {
    if let Some(timing) = super::super::vram::take_before_execute_timing() {
        note_vram_before_execute(&mut sample, timing);
    }
    sample.add_time(ACTIVE_US, active);
    sample.add_time(REFRESH_WAIT_US, refresh_wait);
    sample.add(LOOKS, 1);
    let mut total = LOOK.lock().unwrap();
    merge_look(&mut total, sample.0);
}

pub fn look_counters() -> [u64; LOOK_FIELDS] {
    *LOOK.lock().unwrap()
}

pub fn look_delta(now: [u64; LOOK_FIELDS], before: [u64; LOOK_FIELDS]) -> [u64; LOOK_FIELDS] {
    std::array::from_fn(|i| now[i].wrapping_sub(before[i]))
}

/// Active foreground elapsed time and serialization wait before title submits in one interval.
pub fn look_line(d: [u64; LOOK_FIELDS], secs: u64) -> String {
    let [
        active, refresh_wait, watch, pages, looks, watched, ranges, queue_wait, maintenance, scan, upload,
        runs, transfer_bytes, upload_wait, submit_gate_wait, submit_gate_hold, readback_gate_wait,
        readback_gate_hold, readback_gate_released, texture_select_wait, texture_select_hold,
        textures_visited, texture_dirty_tests, texture_matches, textures_retained,
        vram_gate_wait, vram_device, vram_unmap_poll, vram_state, vram_queue_wait, vram_retirement,
        vram_device_cache_hits, vram_device_queries, vram_calls, vram_mapping_waits,
        vram_reclaim_passes, vram_retirement_passes,
        recheck_ranges, mirrors, texture_upload, own_uploads_wait,
    ] = d;
    let ms = |us: u64| us / 1000;
    let sparse = queue_wait.saturating_add(maintenance).saturating_add(scan).saturating_add(upload).saturating_add(upload_wait);
    let texture_select = texture_select_wait.saturating_add(texture_select_hold);
    let vram = vram_gate_wait
        .saturating_add(vram_device)
        .saturating_add(vram_unmap_poll)
        .saturating_add(vram_state)
        .saturating_add(vram_queue_wait)
        .saturating_add(vram_retirement);
    let attributed = watch
        .saturating_add(sparse)
        .saturating_add(texture_select)
        .saturating_add(vram)
        .saturating_add(recheck_ranges)
        .saturating_add(mirrors)
        .saturating_add(texture_upload)
        .saturating_add(own_uploads_wait);
    format!(
        "looks before submits ({secs} s): {looks} looks did {} ms active work ({:.1} % of the time) after {} ms waiting for the refresh turn: write-watch {} ms ({:.1} MB in {:.1} ranges/look, {pages} pages written); texture select wait/hold {}/{} ms ({textures_visited} visited, {texture_dirty_tests} dirty-tested, {texture_matches} matched, {textures_retained} retained); sparse queue wait/fence+state/scan/upload/ownership wait {}/{}/{}/{}/{} ms ({runs} runs, {:.1} MB zero/dirty bytes); VRAM gate/device/unmap poll/state/queue wait/retire {}/{}/{}/{}/{}/{} ms ({vram_calls} calls, {vram_device_cache_hits} device-cache hits, {vram_device_queries} GetDevice queries, {vram_mapping_waits} mapping waits, {vram_reclaim_passes} reclaim passes, {vram_retirement_passes} retirement passes); upload gate submit wait/hold {}/{} ms, readback wait/hold/released wait+reacquire {}/{}/{} ms; recheck+ranges {} ms, mirrors {} ms, texture upload {} ms, own-upload wait {} ms; other active work {} ms",
        ms(active),
        active as f64 / (secs.max(1) * 10_000) as f64,
        ms(refresh_wait),
        ms(watch),
        watched as f64 / looks.max(1) as f64 / (1 << 20) as f64,
        ranges as f64 / looks.max(1) as f64,
        ms(texture_select_wait),
        ms(texture_select_hold),
        ms(queue_wait),
        ms(maintenance),
        ms(scan),
        ms(upload),
        ms(upload_wait),
        transfer_bytes as f64 / (1 << 20) as f64,
        ms(vram_gate_wait),
        ms(vram_device),
        ms(vram_unmap_poll),
        ms(vram_state),
        ms(vram_queue_wait),
        ms(vram_retirement),
        ms(submit_gate_wait),
        ms(submit_gate_hold),
        ms(readback_gate_wait),
        ms(readback_gate_hold),
        ms(readback_gate_released),
        ms(recheck_ranges),
        ms(mirrors),
        ms(texture_upload),
        ms(own_uploads_wait),
        ms(active.saturating_sub(attributed))
    )
}

/// Pending `[va, va + len)` ranges targeted by tracked GPU writes or write-capable views
/// (`UCL_TILE_TELEMETRY=1` telemetry only; drained into `TileEntry::gpu_written` on log ticks
/// without contending on `STATE` during command-list recording or view creation).
static GPU_WRITE_TELEM: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static HAS_GPU_WRITE_TELEM: AtomicBool = AtomicBool::new(false);
static GPU_WRITE_TELEM_DROPPED: AtomicU64 = AtomicU64::new(0);
const GPU_WRITE_TELEM_CAP: usize = 65_536;

/// Record `[va, va + len)` as a GPU write target inside a sparse window for `UCL_TILE_TELEMETRY=1`
/// telemetry. No-op with zero locking when tile telemetry is disabled or `va` is outside sparse
/// windows. (One in a coherent window is marked for the zero scan, `kernelx::window_use`.)
pub(in crate::hle::d3d12x) fn note_gpu_write_range(va: usize, len: usize) {
    crate::hle::kernelx::window_use::written(va, len);
    note_tile_write_range(va, len);
}

/// The telemetry of `note_gpu_write_range` alone, for a write through a resource: where that is a
/// buffer over a window, its placement marked it already, and a texture's pixels are elsewhere.
pub(in crate::hle::d3d12x) fn note_tile_write_range(va: usize, len: usize) {
    if len == 0 || !super::super::memory_report::tile_telemetry_enabled() {
        return;
    }
    if !crate::gpu::uma::get().is_some_and(|u| u.is_sparse(va)) {
        return;
    }
    let mut g = GPU_WRITE_TELEM.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() < GPU_WRITE_TELEM_CAP {
        g.push((va, len));
        HAS_GPU_WRITE_TELEM.store(true, Ordering::Release);
    } else {
        GPU_WRITE_TELEM_DROPPED.fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn mark_gpu_written_ranges(mapped: &mut FxHashMap<usize, TileEntry>, ranges: &[(usize, usize)]) {
    for &(va, len) in ranges {
        if len == 0 {
            continue;
        }
        let end = va.saturating_add(len);
        let mut t = va & !(TILE - 1);
        while t < end {
            if let Some(e) = mapped.get_mut(&t).filter(|e| e.src == 0) {
                e.gpu_written = true;
            }
            match t.checked_add(TILE) {
                Some(next) => t = next,
                None => break,
            }
        }
    }
}

fn drain_gpu_write_telem(mapped: &mut FxHashMap<usize, TileEntry>) {
    if !HAS_GPU_WRITE_TELEM.swap(false, Ordering::AcqRel) {
        return;
    }
    let ranges = std::mem::take(&mut *GPU_WRITE_TELEM.lock().unwrap_or_else(|e| e.into_inner()));
    mark_gpu_written_ranges(mapped, &ranges);
}

/// Bitflags describing the `0049` tile state of a 64 KiB sparse-window tile VA for zero-page
/// breakdown telemetry (`UCL_ACTIVITY=1`).
pub(crate) const TILE_FLAG_CPU_WRITTEN: u8 = 1 << 0;
pub(crate) const TILE_FLAG_GPU_WRITTEN: u8 = 1 << 1;
pub(crate) const TILE_FLAG_PINNED: u8 = 1 << 2;
pub(crate) const TILE_FLAG_ALIASED: u8 = 1 << 3;
pub(crate) const TILE_FLAG_LAZY: u8 = 1 << 4;
pub(crate) const TILE_FLAG_MIRRORED: u8 = 1 << 5;

/// Read-only snapshot of sparse-window tile states keyed by 64 KiB tile VA.
pub(crate) struct SparseTileStatesSnapshot {
    pub gpu_telem_enabled: bool,
    pub(super) tiles: FxHashMap<usize, u8>,
}

impl SparseTileStatesSnapshot {
    pub(crate) fn get(&self, tile: usize) -> Option<u8> {
        self.tiles.get(&tile).copied()
    }
}

/// Snapshot sparse-window tile states (`cpu-written`, `gpu-written`, `pinned`, `aliased`, `lazy`,
/// `mirrored`) without holding `STATE` across any memory scanning.
pub(crate) fn tile_states_snapshot() -> SparseTileStatesSnapshot {
    let gpu_telem_enabled = super::super::memory_report::tile_telemetry_enabled();
    let mut tiles = FxHashMap::default();
    let mut g = STATE.lock().unwrap();
    let _held = holding(Holder::Other);
    if let Some(s) = g.as_mut() {
        if gpu_telem_enabled {
            drain_gpu_write_telem(&mut s.mapped);
        }
        tiles.reserve(s.mapped.len());
        for (&va, e) in &s.mapped {
            let mut flags = 0u8;
            if e.src != 0 {
                flags |= TILE_FLAG_MIRRORED;
            } else if e.pool == LAZY {
                flags |= TILE_FLAG_LAZY;
            } else {
                if e.sent.iter().any(|p| p.is_some()) {
                    flags |= TILE_FLAG_CPU_WRITTEN;
                }
                if e.gpu_written {
                    flags |= TILE_FLAG_GPU_WRITTEN;
                }
                if s.pinned.contains_key(&e.pool) {
                    flags |= TILE_FLAG_PINNED;
                }
                if s.aliased_tiles.contains_key(&e.pool) {
                    flags |= TILE_FLAG_ALIASED;
                }
            }
            tiles.insert(va, flags);
        }
    }
    SparseTileStatesSnapshot { gpu_telem_enabled, tiles }
}

/// Periodic `UCL_TILE_TELEMETRY=1` breakdown of sparse window own tiles (CPU-written vs unsent
/// split into untouched, pinned, GPU-written, and aliased) plus lazy, mirrored, and dropped counts.
pub fn tile_activity_breakdown() -> Option<String> {
    if !super::super::memory_report::tile_telemetry_enabled() {
        return None;
    }
    let mut g = STATE.lock().unwrap();
    let _held = holding(Holder::Other);
    let s = g.as_mut()?;
    drain_gpu_write_telem(&mut s.mapped);
    let b = unsent_breakdown(&s.mapped, &s.pinned, &s.aliased_tiles);
    let dropped = GPU_WRITE_TELEM_DROPPED.load(Ordering::Relaxed);
    if b.own == 0 && b.listed_lazy == 0 && s.mirrored == 0 && dropped == 0 {
        return None;
    }
    Some(b.format_line(s.mirrored, dropped))
}

/// microseconds in `before_execute`, the wait for the state's lock with it
pub(super) static SUBMIT_US: AtomicU64 = AtomicU64::new(0);

/// `UCL_LOOK_STATS=2`: the parts of what `submit_cost` calls "sparse lock" (`PHASES[0]`: the wait
/// for the state's lock and the work before the scan), in µs but where said: a long wait asks for
/// less work under the lock elsewhere, the parts for less of that work here. (The pages of the
/// tiles that came to show a CPU view are gathered after it: the scan split's gather.)
pub(super) static LOCK_SPLIT: super::super::write_watch_stats::Sums<11> = super::super::write_watch_stats::Sums::new();
pub(super) const LS_SUBMITS: usize = 0;
/// `PHASES[0]` of these submits
pub(super) const LS_ALL: usize = 1;
pub(super) const LS_WAIT: usize = 2;
/// landing finished copies back, and their bytes
pub(super) const LS_BACK: usize = 3;
pub(super) const LS_BACK_BYTES: usize = 4;
/// the tiles over CPU views (`map_mirrors`, `mirror_writes`)
pub(super) const LS_VIEWS: usize = 5;
/// `flush_pending`, its tiles and calls
pub(super) const LS_MAP: usize = 6;
pub(super) const LS_MAP_TILES: usize = 7;
pub(super) const LS_MAP_CALLS: usize = 8;
/// `flush_parked` (with the pools it left free), its tiles
pub(super) const LS_UNMAP: usize = 9;
pub(super) const LS_UNMAP_TILES: usize = 10;

/// so far: [tiles `flush_pending` mapped, its calls, tiles `flush_parked` unmapped, bytes of
/// copies back landed] (read under the state's lock, which all of them are done with)
pub(super) static TILE_WORK: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// so far, always counted: the sparse queue's UpdateTileMappings calls and their tiles, [map
/// calls, tiles mapped, unmap calls, tiles unmapped] in the sparse windows, then the same in
/// the view windows (GPU views). A placed buffer's mapping counts with its window's.
pub(super) static TILE_CALLS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// `calls` UpdateTileMappings of `tiles` tiles of the resource at `base` (`TILE_CALLS`)
pub(super) fn count_tile_calls(base: usize, unmap: bool, calls: usize, tiles: usize) {
    let k = if super::super::gpu_view_demand::is_view(base as u64) { 4 } else { 0 } + if unmap { 2 } else { 0 };
    TILE_CALLS[k].fetch_add(calls as u64, Ordering::Relaxed);
    TILE_CALLS[k + 1].fetch_add(tiles as u64, Ordering::Relaxed);
}

/// `TILE_CALLS` so far, for the periodic log line (`tile_calls_line`)
pub fn tile_calls() -> [u64; 8] {
    std::array::from_fn(|k| TILE_CALLS[k].load(Ordering::Relaxed))
}

/// The tile mapping calls between two `tile_calls`, None when there were none.
pub fn tile_calls_line(now: &[u64; 8], before: &[u64; 8]) -> Option<String> {
    let d: [u64; 8] = std::array::from_fn(|k| now[k].saturating_sub(before[k]));
    if d.iter().all(|&n| n == 0) {
        return None;
    }
    Some(format!(
        "sparse windows {} calls mapping {} tiles, {} calls unmapping {} tiles; GPU views {} calls mapping {} tiles, {} calls unmapping {} tiles",
        d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]
    ))
}

/// The GPU-view diagnostics' counts (`VS`), all zero but the asks before there is a state.
pub(super) fn view_stats() -> [u64; VS] {
    let mut x = [0u64; VS];
    x[0] = VIEW_ASKED.load(Ordering::Relaxed);
    let g = lock_state();
    let _held = holding(Holder::Other);
    let Some(s) = g.as_ref() else { return x };
    let d = &s.diag;
    let rest = [s.counts.fills, s.counts.given_back, d.kept, d.back[0], d.back[1], d.back[2], d.back[3], d.back_bytes, d.submits, d.deferred];
    x[1..VS_NOW].copy_from_slice(&rest);
    let now = [s.mirrored, s.kept.len(), s.later.len() + s.asks.len(), s.refused.len()];
    for (k, n) in now.into_iter().enumerate() {
        x[VS_NOW + k] = n as u64;
    }
    x
}

/// The GPU-view diagnostics' line between two `view_stats`, None when nothing was counted.
pub(super) fn view_stats_line(now: &[u64; VS], before: &[u64; VS]) -> Option<String> {
    let d: [u64; VS_NOW] = std::array::from_fn(|k| now[k].saturating_sub(before[k]));
    if d.iter().all(|&n| n == 0) {
        return None;
    }
    Some(format!(
        "GPU-view tiles (2 s): {} asked for, {} filled, {} given back, {} kept; back after 0-1 / 2-8 / 9-64 / more submits: {} / {} / {} / {} ({:.1} MB filled again); {} of {} submits left asked tiles waiting; now {} with video memory, {} kept, {} waiting, {} refused",
        d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8] as f64 / (1 << 20) as f64, d[10], d[9],
        now[VS_NOW], now[VS_NOW + 1], now[VS_NOW + 2], now[VS_NOW + 3]
    ))
}

/// `view_stats_line` every 2 s on a thread of its own (`ViewSwitches::stats`; once).
pub(super) fn start_view_stats() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("ucl-view-stats".into()).spawn(|| {
            let mut before = view_stats();
            loop {
                std::thread::sleep(std::time::Duration::from_secs(2));
                let now = view_stats();
                if let Some(line) = view_stats_line(&now, &before) {
                    crate::xlog_info!("D3D12.X: {line}");
                }
                before = now;
            }
        });
    });
}

/// The sparse lock split line of `x` (`LOCK_SPLIT`'s sums), as averages a submit.
pub(super) fn lock_split_line(x: &[u64; 11]) -> String {
    let n = x[LS_SUBMITS].max(1) as f64;
    let ms = |k: usize| x[k] as f64 / n / 1e3;
    let parts = [LS_WAIT, LS_BACK, LS_VIEWS, LS_MAP, LS_UNMAP].iter().map(|&k| x[k]).sum::<u64>();
    format!(
        "sparse lock split ({} submits): wait {:.3} ms, copies back {:.3} ms ({:.0} KB), GPU-view tiles {:.3} ms, mappings {:.3} ms ({:.1} tiles in {:.1} calls), unmappings {:.3} ms ({:.1} tiles), rest {:.3} ms a submit (of {:.3} ms)",
        x[LS_SUBMITS],
        ms(LS_WAIT),
        ms(LS_BACK),
        x[LS_BACK_BYTES] as f64 / n / 1024.0,
        ms(LS_VIEWS),
        ms(LS_MAP),
        x[LS_MAP_TILES] as f64 / n,
        x[LS_MAP_CALLS] as f64 / n,
        ms(LS_UNMAP),
        x[LS_UNMAP_TILES] as f64 / n,
        x[LS_ALL].saturating_sub(parts) as f64 / n / 1e3,
        ms(LS_ALL)
    )
}

/// Who holds `STATE` (`HOLDER`): the time a submit waits for it is put down to the holder it found
/// there when it began to wait, and each holder's own time under it is summed (`UCL_LOOK_STATS=2`,
/// with the sparse lock split line).
#[derive(Clone, Copy)]
#[repr(u8)]
pub(super) enum Holder {
    Nobody = 0,
    Submit,
    After,
    Ranges,
    Settle,
    ReadbackThread,
    TileMaps,
    Commits,
    Sources,
    Buffers,
    CpuRead,
    Other,
}
pub(super) const HOLDERS: usize = 12;
const HOLDER_NAMES: [&str; HOLDERS] = [
    "nobody",
    "submits",
    "after stages",
    "ranges",
    "copies back settled",
    "readback thread",
    "put-off mappings",
    "commits",
    "GPU-view sources",
    "placed buffers",
    "CPU reads",
    "other",
];
pub(super) static HOLDER: AtomicU8 = AtomicU8::new(0);
/// Win32 thread ID currently holding global `STATE` via `holding`, or `0` when unlocked.
/// Updated strictly while `STATE` is held (set after lock, cleared before unlock) so lock-free
/// commit recovery can detect self-ownership without taking any lock or allocating.
pub(super) static STATE_OWNER: AtomicU32 = AtomicU32::new(0);
/// [µs each holder held the lock], [µs submits waited behind each], then the submit's other
/// waits for it: in its after stage, and for its ranges
pub(super) static HELD: super::super::write_watch_stats::Sums<{ 2 * HOLDERS + 2 }> = super::super::write_watch_stats::Sums::new();
pub(super) const HELD_AFTER_WAIT: usize = 2 * HOLDERS;
pub(super) const HELD_RANGES_WAIT: usize = 2 * HOLDERS + 1;

/// Whether the calling thread currently holds global `STATE`.
pub(crate) fn state_held_by_current_thread() -> bool {
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    tid != 0 && STATE_OWNER.load(Ordering::Acquire) == tid
}

/// `STATE` is held by its holder until this is dropped (declared after the guard: it goes first).
pub(super) struct Holding(Holder, Option<std::time::Instant>);

pub(super) fn holding(who: Holder) -> Holding {
    HOLDER.store(who as u8, Ordering::Relaxed);
    STATE_OWNER.store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, Ordering::Release);
    let timed = super::super::write_watch_stats::deep() || super::super::view_parts::global().is_some();
    Holding(who, timed.then(std::time::Instant::now))
}

impl Drop for Holding {
    fn drop(&mut self) {
        STATE_OWNER.store(0, Ordering::Release);
        HOLDER.store(Holder::Nobody as u8, Ordering::Relaxed);
        if let Some(t) = self.1 {
            HELD.add(self.0 as usize, t.elapsed().as_micros() as u64);
            if let Some(parts) = super::super::view_parts::global() {
                parts.note_time(super::super::view_parts::Took::State, t.elapsed());
            }
        }
    }
}

#[cfg(test)]
pub(crate) struct TestStateHold {
    // Field drop order is top-to-bottom: `_held` drops (clearing `STATE_OWNER`) before `_guard`
    // releases `STATE`.
    pub(super) _held: Holding,
    pub(super) _guard: std::sync::MutexGuard<'static, Option<State>>,
}

#[cfg(test)]
pub(crate) fn hold_state_for_test() -> TestStateHold {
    let guard = STATE.lock().unwrap();
    let held = holding(Holder::Other);
    TestStateHold { _held: held, _guard: guard }
}

/// The holders part of the sparse lock split line (`HELD`'s sums over `submits`), in ms a submit:
/// who held the lock how long, and whom the submits' waits for it were behind.
pub(super) fn holders_line(x: &[u64; 2 * HOLDERS + 2], submits: u64) -> String {
    let n = submits.max(1) as f64;
    let part = |from: usize| -> String {
        let items: Vec<String> = (0..HOLDERS).filter(|&k| x[from + k] > 0).map(|k| format!("{} {:.3}", HOLDER_NAMES[k], x[from + k] as f64 / n / 1e3)).collect();
        if items.is_empty() { "none".into() } else { items.join(", ") }
    };
    format!(
        "held by: {} ms a submit; waits behind: {} ms a submit; the submit's other waits for it: after stage {:.3}, ranges {:.3} ms a submit",
        part(0),
        part(HOLDERS),
        x[HELD_AFTER_WAIT] as f64 / n / 1e3,
        x[HELD_RANGES_WAIT] as f64 / n / 1e3
    )
}

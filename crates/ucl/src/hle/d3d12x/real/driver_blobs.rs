//! The driver's compiled forms of pipelines kept in memory, and the keys they are found by.
use super::*;

/// A bounded set of driver blobs plus capture/publication ownership for duplicate builders.
pub(super) struct DriverBlobs<K> {
    pub(super) blobs: Mutex<Option<(HashMap<K, std::sync::Arc<Vec<u8>>>, usize)>>,
    keeping: Mutex<Option<(HashSet<K>, HashMap<K, std::sync::Weak<Vec<u8>>>)>>,
    /// Encoded monotonic timestamp (`0` = untouched; `ms + 1` = last touch in `ram_telemetry::now_ms`).
    last_touch_ms: AtomicU64,
}

impl<K: Copy + Eq + std::hash::Hash> DriverBlobs<K> {
    pub(super) const fn new() -> Self {
        Self {
            blobs: Mutex::new(None),
            keeping: Mutex::new(None),
            last_touch_ms: AtomicU64::new(0),
        }
    }

    #[inline]
    fn touch(&self) {
        self.last_touch_ms
            .store(crate::ram_telemetry::now_ms().saturating_add(1), Ordering::Relaxed);
    }

    fn telemetry_stats(&self) -> (u64, usize, Option<u64>) {
        let (bytes, entries) = {
            let g = self.blobs.lock().unwrap_or_else(|e| e.into_inner());
            g.as_ref().map_or((0, 0), |(map, total)| (*total as u64, map.len()))
        };
        let raw = self.last_touch_ms.load(Ordering::Relaxed);
        (bytes, entries, (raw > 0).then(|| raw - 1))
    }

    fn get(&self, key: K) -> Option<std::sync::Arc<Vec<u8>>> {
        let got = self.blobs.lock().unwrap().as_ref().and_then(|(map, _)| map.get(&key).cloned());
        if got.is_some() {
            self.touch();
        }
        got
    }

    fn contains(&self, key: K) -> bool {
        self.blobs.lock().unwrap().as_ref().is_some_and(|(map, _)| map.contains_key(&key))
    }

    fn reserve(&self, key: K) -> bool {
        let blobs = self.blobs.lock().unwrap();
        if blobs.as_ref().is_some_and(|(map, _)| map.contains_key(&key)) {
            return false;
        }
        let mut guard = self.keeping.lock().unwrap();
        let (active, persisted) = guard.get_or_insert_with(|| (HashSet::new(), HashMap::new()));
        !persisted.contains_key(&key) && active.insert(key)
    }

    /// Only successful disk hits pass here. A fresh capture (including failed
    /// disk writes) still goes through reserve/finish regardless of the policy.
    pub(super) fn admit_disk_hit(&self, key: K, blob: &std::sync::Arc<Vec<u8>>, limit: usize) -> bool {
        if driver_blob_reclaim_enabled()
            && skip_disk_admission(crate::util::under_wine(), driver_blob_host_bytes(), driver_blob_pressure())
        {
            return false;
        }
        self.admit(key, blob.clone(), limit)
    }

    /// Admit the exact disk generation accepted by the driver without copying it. Holding both
    /// locks excludes a builder reservation between the presence check and insertion.
    pub(super) fn admit(&self, key: K, blob: std::sync::Arc<Vec<u8>>, limit: usize) -> bool {
        static CEILING: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let ceiling = *CEILING.get_or_init(|| {
            driver_disk_ceiling(std::env::var("UCL_DRIVER_BLOBS_DISK_MB").ok().as_deref())
        });
        self.admit_with_ceiling(key, blob, resolved_driver_blob_ram_limit(limit), ceiling)
    }

    /// The disk-hit watermark counts all current entries. Fresh captures in
    /// finish still have their full budget, including after a failed write.
    fn admit_with_ceiling(
        &self, key: K, blob: std::sync::Arc<Vec<u8>>, limit: usize, ceiling: usize,
    ) -> bool {
        let limit = limit.min(ceiling);
        let mut blobs = self.blobs.lock().unwrap();
        let mut keeping = self.keeping.lock().unwrap();
        let (active, persisted) = keeping.get_or_insert_with(|| (HashSet::new(), HashMap::new()));
        if active.contains(&key) {
            return false;
        }
        let (map, total) = blobs.get_or_insert_with(|| (HashMap::new(), 0));
        if map.contains_key(&key) || blob.len() > limit.saturating_sub(*total) {
            return false;
        }
        *total += blob.len();
        persisted.insert(key, std::sync::Arc::downgrade(&blob));
        map.insert(key, blob);
        self.touch();
        true
    }

    fn finish(&self, key: K, blob: Option<std::sync::Arc<Vec<u8>>>, limit: usize, persisted: bool) {
        let limit = resolved_driver_blob_ram_limit(limit);
        let mut generation = None;
        // Publish the entry and its matching Weak in the same critical section.
        // A rejection between the two would otherwise leave a stale marker.
        let mut blobs = self.blobs.lock().unwrap();
        if let Some(blob) = blob {
            let (map, total) = blobs.get_or_insert_with(|| (HashMap::new(), 0));
            if !map.contains_key(&key) && blob.len() <= limit.saturating_sub(*total) {
                *total += blob.len();
                map.insert(key, blob);
                generation = map.get(&key).map(std::sync::Arc::downgrade);
                self.touch();
            }
        }
        let mut guard = self.keeping.lock().unwrap();
        let (active, stored) = guard.as_mut().unwrap();
        active.remove(&key);
        if persisted {
            stored.insert(key, generation.unwrap_or_default());
        }
    }

    /// Drop only exact disk generations with no other strong owners. Retire the
    /// matching Weak atomically so a later disk miss or rejection can recapture.
    /// Leave disk-only markers, outstanding calls and RAM-only blobs alone.
    fn reclaim_persisted(&self, now_ms: u64, pressure: bool) -> usize {
        let mut retired = Vec::new();
        let released = {
            let Ok(mut blobs) = self.blobs.try_lock() else { return 0 };
            let Some((map, total)) = blobs.as_mut() else { return 0 };
            let last = self.last_touch_ms.load(Ordering::Relaxed);
            if map.is_empty() || (!pressure && (last == 0 || now_ms.saturating_sub(last - 1) < DRIVER_BLOB_IDLE_MS)) {
                return 0;
            }
            let Ok(mut keeping) = self.keeping.try_lock() else { return 0 };
            let Some((active, stored)) = keeping.as_mut() else { return 0 };
            let before = *total;
            map.retain(|key, blob| {
                if active.contains(key) || std::sync::Arc::strong_count(blob) != 1
                    || !stored.get(key).is_some_and(|weak| weak.as_ptr() == std::sync::Arc::as_ptr(blob))
                {
                    return true;
                }
                stored.remove(key);
                *total -= blob.len();
                retired.push(blob.clone());
                false
            });
            before - *total
        };
        // Never free large byte buffers under either cache lock.
        drop(retired);
        released
    }

    /// Remove only the generation that a rejected lookup actually used. A builder may have
    /// published a replacement under the same key while that driver call was in flight.
    fn forget_if(&self, key: K, expected: &std::sync::Arc<Vec<u8>>) -> bool {
        let removed = if let Some((map, total)) = self.blobs.lock().unwrap().as_mut() {
            if map.get(&key).is_some_and(|blob| std::sync::Arc::ptr_eq(blob, expected)) {
                let blob = map.remove(&key).unwrap();
                *total -= blob.len();
                true
            } else {
                false
            }
        } else {
            false
        };
        if removed {
            if let Some((_, persisted)) = self.keeping.lock().unwrap().as_mut() {
                if persisted.get(&key).and_then(std::sync::Weak::upgrade)
                    .is_some_and(|blob| std::sync::Arc::ptr_eq(&blob, expected))
                {
                    persisted.remove(&key);
                }
            }
        }
        removed
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn forget(&self, key: K) {
        if let Some((map, total)) = self.blobs.lock().unwrap().as_mut() {
            if let Some(blob) = map.remove(&key) {
                *total -= blob.len();
            }
        }
        if let Some((_, persisted)) = self.keeping.lock().unwrap().as_mut() {
            persisted.remove(&key);
        }
    }
}

/// The driver's compiled form of translated compute programs (`GetCachedBlob`), keyed by
/// (identity hash, root signature, domain or compute flags), up to `COMPUTE_BLOBS_MAX` bytes
/// across ordinary compute and both two-pass PSOs.
pub(super) static COMPUTE_BLOBS: DriverBlobs<(u64, usize, i32)> = DriverBlobs::new();
pub(super) const COMPUTE_BLOBS_MAX: usize = 512 << 20;
/// Cap each in-memory driver blob cache under Wine so unified-memory hosts do not retain
/// hundreds of MiB of duplicated `GetCachedBlob` copies alongside live Vulkan pipelines.
pub(super) const DRIVER_BLOBS_WINE_CAP: usize = 32 << 20;
/// Host physical RAM threshold (16 GiB) at or below which native Windows scales in-memory
/// driver blob caches down from `512 + 256 MiB` to `96 + 64 MiB`.
pub(super) const DRIVER_BLOBS_LOW_RAM_BYTES: u64 = 16 << 30;
pub(super) const COMPUTE_BLOBS_LOW_RAM_CAP: usize = 96 << 20;
pub(super) const GRAPHICS_BLOBS_LOW_RAM_CAP: usize = 64 << 20;

pub(super) fn driver_blob_ram_limit_for(
    limit: usize,
    under_wine: bool,
    total_phys: Option<u64>,
    env_mb: Option<&str>,
) -> usize {
    if let Some(mb) = env_mb.and_then(|v| v.trim().parse::<usize>().ok()).filter(|&mb| mb > 0) {
        return mb.clamp(1, 2048) << 20;
    }
    if under_wine {
        return limit.min(DRIVER_BLOBS_WINE_CAP);
    }
    if total_phys.is_some_and(|ram| ram > 0 && ram <= DRIVER_BLOBS_LOW_RAM_BYTES) {
        let cap = if limit >= COMPUTE_BLOBS_MAX {
            COMPUTE_BLOBS_LOW_RAM_CAP
        } else {
            GRAPHICS_BLOBS_LOW_RAM_CAP
        };
        return limit.min(cap);
    }
    limit
}

/// Per-cache admission watermark, in MiB. Never raises the existing hard limit.
/// Unset, invalid and zero keep the original admission policy.
fn driver_disk_ceiling(env_mb: Option<&str>) -> usize {
    env_mb.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&mb| mb > 0)
        .and_then(|mb| mb.checked_mul(1 << 20))
        .unwrap_or(usize::MAX)
}

fn driver_blob_host_bytes() -> Option<u64> {
    static TOTAL_PHYS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *TOTAL_PHYS.get_or_init(crate::ram_budget::total_physical)
}

fn resolved_driver_blob_ram_limit(limit: usize) -> usize {
    static ENV_MB: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let env_mb = ENV_MB.get_or_init(|| std::env::var("UCL_DRIVER_BLOBS_MAX_MB").ok()).as_deref();
    driver_blob_ram_limit_for(limit, crate::util::under_wine(), driver_blob_host_bytes(), env_mb)
}

const DRIVER_BLOB_IDLE_MS: u64 = 30_000;

pub(super) fn parse_driver_blob_reclaim(env: Option<&str>, under_wine: bool) -> bool {
    match env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => true,
        _ => under_wine,
    }
}

fn driver_blob_reclaim_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_driver_blob_reclaim(
            std::env::var("UCL_DRIVER_BLOBS_RECLAIM").ok().as_deref(),
            crate::util::under_wine(),
        )
    })
}

fn driver_blob_pressure() -> bool {
    crate::ram_telemetry::cached_avail_phys_mb()
        .is_some_and(|mb| mb < crate::ram_telemetry::l0_spill_host_floor_mb())
}

fn skip_disk_admission(wine: bool, total: Option<u64>, pressure: bool) -> bool {
    pressure || wine || total.is_some_and(|bytes| bytes > 0 && bytes <= DRIVER_BLOBS_LOW_RAM_BYTES)
}

/// Poll from the existing two-second PSO worker, never from a draw or a RAM report.
///
/// `UCL_RECLAIM_EXPIRED_SHADERS=1` sweeps expired weak shader-blob entries on every poll
/// regardless of `driver_blob_pressure()` (on PS5, Wine's 1024 MiB `ullAvailPhys` floor keeps
/// `pressure == false`). Persisted driver-blob reclaim still respects `pressure` and
/// `DRIVER_BLOB_IDLE_MS`.
pub(in crate::hle::d3d12x) fn reclaim_idle_driver_blobs() {
    static EXPIRED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let sweep = *EXPIRED.get_or_init(|| std::env::var("UCL_RECLAIM_EXPIRED_SHADERS").as_deref() == Ok("1"));
    let reclaim = driver_blob_reclaim_enabled();
    if !sweep && !reclaim { return; }
    let pressure = driver_blob_pressure();
    reclaim_idle_driver_blobs_with(sweep, reclaim, pressure);
}

fn reclaim_idle_driver_blobs_with(sweep: bool, reclaim: bool, pressure: bool) {
    if sweep {
        super::owned_desc::reclaim_expired_shader_blobs();
    }
    if !reclaim { return; }
    let now = crate::ram_telemetry::now_ms();
    let compute = COMPUTE_BLOBS.reclaim_persisted(now, pressure);
    let graphics = GRAPHICS_BLOBS.reclaim_persisted(now, pressure);
    if compute != 0 || graphics != 0 {
        crate::xlog_info!("D3D12.X: driver blob reclaim pressure={pressure} compute_bytes={compute} graphics_bytes={graphics}");
    }
}

#[cfg(test)]
pub(super) fn driver_blob_ram_limit(limit: usize, under_wine: bool) -> usize {
    driver_blob_ram_limit_for(limit, under_wine, None, None)
}
/// smaller programs mostly compile in milliseconds: not kept in memory (a slow build only on
/// disk: `keep_driver_blob_at`)
pub(super) const COMPUTE_BLOB_MIN_DXIL: usize = 16 << 10;

#[cfg_attr(not(test), allow(dead_code))]
fn compute_blob_key(dxil: &[u8], rs: usize, flags: i32) -> (u64, usize, i32) {
    compute_blob_key_for(dxil, rs, flags, 0)
}

pub(super) fn compute_blob_key_for(dxil: &[u8], rs: usize, flags: i32, node_mask: u32) -> (u64, usize, i32) {
    compute_blob_key_for_gen(dxil, rs, flags, node_mask, driver_cache::GENERATION)
}

pub(super) fn compute_blob_key_for_gen(
    dxil: &[u8], rs: usize, flags: i32, node_mask: u32, generation: u32,
) -> (u64, usize, i32) {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    generation.hash(&mut h);
    dxil.hash(&mut h);
    node_mask.hash(&mut h);
    (h.finish(), rs, flags)
}

pub(super) fn compute_blob(key: (u64, usize, i32)) -> Option<std::sync::Arc<Vec<u8>>> {
    let hit = COMPUTE_BLOBS.get(key);
    super::super::pso_manifest::note_ram_lookup(key.0, hit.is_some());
    hit
}

pub(super) fn has_compute_blob(key: (u64, usize, i32)) -> bool {
    COMPUTE_BLOBS.contains(key)
}

#[cfg_attr(not(test), allow(dead_code))]
fn forget_compute_blob(key: (u64, usize, i32)) {
    COMPUTE_BLOBS.forget(key);
}

pub(super) fn forget_compute_blob_if(key: (u64, usize, i32), expected: &std::sync::Arc<Vec<u8>>) -> bool {
    super::super::pso_manifest::note_blob_refused(super::super::pso_manifest::BuildMissReason::RefusedOther, false);
    COMPUTE_BLOBS.forget_if(key, expected)
}

#[cfg(test)]
mod compute_blob_tests;

/// Read `GetCachedBlob` from either an adopted or raw PC `ID3D12PipelineState`.
pub(super) unsafe fn read_pso_cached_blob(pso: *mut c_void) -> Option<Vec<u8>> {
    if pso.is_null() {
        return None;
    }
    let blob = if is_adopted(pso) {
        type GetBlob = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT;
        let get: GetBlob = std::mem::transmute(orig_fn(pso, slot_of(pso, "GetCachedBlob")));
        let mut out = std::ptr::null_mut();
        if get(pso, &mut out) < 0 || out.is_null() {
            return None;
        }
        ID3DBlob::from_raw(out)
    } else {
        ID3D12PipelineState::from_raw_borrowed(&pso)?.GetCachedBlob().ok()?
    };
    let size = blob.GetBufferSize();
    let data = blob.GetBufferPointer().cast::<u8>();
    if size == 0 || data.is_null() {
        return None;
    }
    Some(std::slice::from_raw_parts(data, size).to_vec())
}

/// Offer the exact result and duration of one successful build to the bounded RAM cache and,
/// when slow (`driver_cache::keep_threshold`), the disk cache. One same-key owner captures and
/// publishes at a time: another completed builder cannot charge its duration to these bytes or
/// overwrite them afterward. The captured blob comes back (for `warm_replay::accepted`).
pub(super) fn keep_driver_blob<K: Copy + Eq + std::hash::Hash>(
    cache: &DriverBlobs<K>, limit: usize, key: K, dxil_len: usize,
    disk: Option<&std::path::Path>, took: std::time::Duration, read: impl FnOnce() -> Option<Vec<u8>>,
) -> Option<std::sync::Arc<Vec<u8>>> {
    keep_driver_blob_at(cache, limit, key, dxil_len, disk, took, driver_cache::keep_threshold(), read)
}

/// `keep_driver_blob` with a disk threshold of `min` (a compute pipeline's:
/// `driver_cache::compute_keep_threshold`). A program under `COMPUTE_BLOB_MIN_DXIL` keeps no blob
/// in memory, but its slow build still keeps one on disk: a small program without its file is
/// compiled again in every run, at its first bind (a retail title's thread spent 228 ms in the
/// driver on one of 4 KB). A preparation worker (`PREPARING`) builds each pipeline once, for the
/// disk: every blob is kept there whatever its size and time, none in memory.
#[allow(clippy::too_many_arguments)]
pub(super) fn keep_driver_blob_at<K: Copy + Eq + std::hash::Hash>(
    cache: &DriverBlobs<K>, limit: usize, key: K, dxil_len: usize,
    disk: Option<&std::path::Path>, took: std::time::Duration, min: std::time::Duration,
    read: impl FnOnce() -> Option<Vec<u8>>,
) -> Option<std::sync::Arc<Vec<u8>>> {
    let preparing = PREPARING.load(Ordering::Relaxed);
    let min = if preparing { std::time::Duration::ZERO } else { min };
    let memory = !preparing && (dxil_len >= COMPUTE_BLOB_MIN_DXIL || driver_cache::keep_fixtures());
    let to_disk = disk.is_some() && driver_cache::worth_keeping(took, min);
    if !(memory || to_disk) || !cache.reserve(key) {
        super::super::pso_manifest::note_store_outcome(super::super::pso_manifest::BuildStoreOutcome::Skipped);
        return None;
    }
    let mut keep_turn = disk.filter(|_| to_disk).and_then(|path| driver_cache::KeepTurn::new(path, took, min));
    let Some(bytes) = read().filter(|bytes| !bytes.is_empty()) else {
        if let Some(turn) = keep_turn.as_mut() {
            turn.record_capture_failed();
        }
        cache.finish(key, None, limit, false);
        super::super::pso_manifest::note_store_outcome(super::super::pso_manifest::BuildStoreOutcome::Err);
        return None;
    };
    let blob = std::sync::Arc::new(bytes);
    // Publish to disk before exposing the blob through RAM: a concurrent consumer cannot reject
    // this generation while its staging file is being renamed into place.
    let persisted = keep_turn.as_mut().is_some_and(|turn| turn.store(&blob));
    // (a blob for the disk only still releases the key, and marks it persisted when written)
    cache.finish(key, memory.then(|| blob.clone()), limit, persisted);
    let outcome = if persisted {
        super::super::pso_manifest::BuildStoreOutcome::Stored
    } else if keep_turn.is_some() {
        super::super::pso_manifest::BuildStoreOutcome::Err
    } else if memory {
        super::super::pso_manifest::BuildStoreOutcome::StoredMem
    } else {
        super::super::pso_manifest::BuildStoreOutcome::Skipped
    };
    super::super::pso_manifest::note_store_outcome(outcome);
    Some(blob)
}

/// The driver's compiled form of translated graphics pipelines (`GetCachedBlob`),
/// keyed by `(full_state_and_shader_hash, total_dxil_bytes, effective_root_signature)`, up to
/// `GRAPHICS_BLOBS_MAX`. The root address scopes RAM entries to the device; persisted paths are
/// already adapter-scoped and encode the root's static-sampler ABI in the state hash.
pub(super) static GRAPHICS_BLOBS: DriverBlobs<(u64, usize, usize)> = DriverBlobs::new();
pub(super) const GRAPHICS_BLOBS_MAX: usize = 256 << 20;

pub(super) fn graphics_blob(key: (u64, usize, usize)) -> Option<std::sync::Arc<Vec<u8>>> {
    let hit = GRAPHICS_BLOBS.get(key);
    super::super::pso_manifest::note_ram_lookup(key.0, hit.is_some());
    hit
}

pub(super) fn forget_graphics_blob_if(key: (u64, usize, usize), expected: &std::sync::Arc<Vec<u8>>) -> bool {
    super::super::pso_manifest::note_blob_refused(super::super::pso_manifest::BuildMissReason::RefusedOther, false);
    GRAPHICS_BLOBS.forget_if(key, expected)
}

/// Cheap RAM telemetry snapshot: `(compute_bytes, graphics_bytes, total_entries, last_touch_ms)`.
pub(crate) fn ram_telemetry_stats() -> (u64, u64, usize, Option<u64>) {
    let (cb, ce, ct) = COMPUTE_BLOBS.telemetry_stats();
    let (gb, ge, gt) = GRAPHICS_BLOBS.telemetry_stats();
    let last_touch = match (ct, gt) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    (cb, gb, ce.saturating_add(ge), last_touch)
}

/// Deterministic FNV-1a digest of every field in a translated PC graphics PSO (shaders, static
/// samplers, blend/rasterizer/depth-stencil state, input layout, render target / depth formats,
/// sample desc, topology, flags) for in-memory and on-disk driver blob caching.
#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn graphics_blob_key(
    copy: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    vs_dxil: &[u8],
    ps_dxil: Option<&[u8]>,
    gs_dxil: Option<&[u8]>,
    samplers: &[crate::gpu::recomp::pso::StaticSampler],
) -> (u64, usize) {
    graphics_blob_key_for_gen_stages(copy, vs_dxil, ps_dxil, gs_dxil, samplers, 0, driver_cache::GENERATION)
}

/// Like [`graphics_blob_key`], also keying the effective VS/PS static-sampler split count
/// matching `abi_rs_for_stages` (`0` when `vs_samplers == 0 || vs_samplers >= samplers.len()`).
pub(in crate::hle::d3d12x) unsafe fn graphics_blob_key_for_stages(
    copy: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    vs_dxil: &[u8],
    ps_dxil: Option<&[u8]>,
    gs_dxil: Option<&[u8]>,
    samplers: &[crate::gpu::recomp::pso::StaticSampler],
    vs_samplers: usize,
) -> (u64, usize) {
    graphics_blob_key_for_gen_stages(copy, vs_dxil, ps_dxil, gs_dxil, samplers, vs_samplers, driver_cache::GENERATION)
}

#[cfg(test)]
pub(super) unsafe fn graphics_blob_key_for_gen(
    copy: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    vs_dxil: &[u8],
    ps_dxil: Option<&[u8]>,
    gs_dxil: Option<&[u8]>,
    samplers: &[crate::gpu::recomp::pso::StaticSampler],
    generation: u32,
) -> (u64, usize) {
    graphics_blob_key_for_gen_stages(copy, vs_dxil, ps_dxil, gs_dxil, samplers, 0, generation)
}

pub(super) unsafe fn graphics_blob_key_for_gen_stages(
    copy: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    vs_dxil: &[u8],
    ps_dxil: Option<&[u8]>,
    gs_dxil: Option<&[u8]>,
    samplers: &[crate::gpu::recomp::pso::StaticSampler],
    vs_samplers: usize,
    generation: u32,
) -> (u64, usize) {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let feed = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let feed_u64 = |h: &mut u64, v: u64| feed(h, &v.to_le_bytes());
    let feed_u32 = |h: &mut u64, v: u32| feed(h, &v.to_le_bytes());
    let feed_u8 = |h: &mut u64, v: u8| feed(h, &[v]);

    feed_u32(&mut h, generation);
    feed_u64(&mut h, crate::gpu::shader::fnv64(vs_dxil));
    feed_u64(&mut h, vs_dxil.len() as u64);
    if let Some(ps) = ps_dxil {
        feed_u64(&mut h, crate::gpu::shader::fnv64(ps));
        feed_u64(&mut h, ps.len() as u64);
    } else {
        feed_u64(&mut h, 0);
    }
    if let Some(gs) = gs_dxil {
        feed_u64(&mut h, crate::gpu::shader::fnv64(gs));
        feed_u64(&mut h, gs.len() as u64);
    } else {
        feed_u64(&mut h, 0);
    }
    feed_u64(&mut h, samplers.len() as u64);
    for (w, cmp) in samplers {
        for &x in w {
            feed_u32(&mut h, x);
        }
        feed_u8(&mut h, *cmp as u8);
    }
    let eff_vs = if vs_samplers < samplers.len() { vs_samplers } else { 0 };
    if eff_vs > 0 {
        feed_u32(&mut h, 0x5653_5350); // "VSSP": split VS/PS static-sampler root visibility
        feed_u64(&mut h, eff_vs as u64);
    }
    // Hash BlendState, RasterizerState, and DepthStencilState field-by-field so struct
    // padding bytes (e.g. D3D12_RENDER_TARGET_BLEND_DESC tail padding and the 2 bytes after
    // DepthStencilState.StencilWriteMask) never cause nondeterministic cache keys.
    let bs = &copy.BlendState;
    feed_u32(&mut h, bs.AlphaToCoverageEnable.0 as u32);
    feed_u32(&mut h, bs.IndependentBlendEnable.0 as u32);
    for rt in &bs.RenderTarget {
        feed_u32(&mut h, rt.BlendEnable.0 as u32);
        feed_u32(&mut h, rt.LogicOpEnable.0 as u32);
        feed_u32(&mut h, rt.SrcBlend.0 as u32);
        feed_u32(&mut h, rt.DestBlend.0 as u32);
        feed_u32(&mut h, rt.BlendOp.0 as u32);
        feed_u32(&mut h, rt.SrcBlendAlpha.0 as u32);
        feed_u32(&mut h, rt.DestBlendAlpha.0 as u32);
        feed_u32(&mut h, rt.BlendOpAlpha.0 as u32);
        feed_u32(&mut h, rt.LogicOp.0 as u32);
        feed_u8(&mut h, rt.RenderTargetWriteMask);
    }
    feed_u32(&mut h, copy.SampleMask);
    let rs = &copy.RasterizerState;
    feed_u32(&mut h, rs.FillMode.0 as u32);
    feed_u32(&mut h, rs.CullMode.0 as u32);
    feed_u32(&mut h, rs.FrontCounterClockwise.0 as u32);
    feed_u32(&mut h, rs.DepthBias as u32);
    feed_u32(&mut h, rs.DepthBiasClamp.to_bits());
    feed_u32(&mut h, rs.SlopeScaledDepthBias.to_bits());
    feed_u32(&mut h, rs.DepthClipEnable.0 as u32);
    feed_u32(&mut h, rs.MultisampleEnable.0 as u32);
    feed_u32(&mut h, rs.AntialiasedLineEnable.0 as u32);
    feed_u32(&mut h, rs.ForcedSampleCount);
    feed_u32(&mut h, rs.ConservativeRaster.0 as u32);
    let ds = &copy.DepthStencilState;
    feed_u32(&mut h, ds.DepthEnable.0 as u32);
    feed_u32(&mut h, ds.DepthWriteMask.0 as u32);
    feed_u32(&mut h, ds.DepthFunc.0 as u32);
    feed_u32(&mut h, ds.StencilEnable.0 as u32);
    feed_u8(&mut h, ds.StencilReadMask);
    feed_u8(&mut h, ds.StencilWriteMask);
    for op in [&ds.FrontFace, &ds.BackFace] {
        feed_u32(&mut h, op.StencilFailOp.0 as u32);
        feed_u32(&mut h, op.StencilDepthFailOp.0 as u32);
        feed_u32(&mut h, op.StencilPassOp.0 as u32);
        feed_u32(&mut h, op.StencilFunc.0 as u32);
    }
    feed_u32(&mut h, copy.InputLayout.NumElements);
    if copy.InputLayout.NumElements > 0 && !copy.InputLayout.pInputElementDescs.is_null() {
        let elems = std::slice::from_raw_parts(copy.InputLayout.pInputElementDescs, copy.InputLayout.NumElements as usize);
        for e in elems {
            if !e.SemanticName.0.is_null() {
                feed(&mut h, std::ffi::CStr::from_ptr(e.SemanticName.0 as *const std::ffi::c_char).to_bytes_with_nul());
            } else {
                feed(&mut h, &[0]);
            }
            feed_u32(&mut h, e.SemanticIndex);
            feed_u32(&mut h, e.Format.0 as u32);
            feed_u32(&mut h, e.InputSlot);
            feed_u32(&mut h, e.AlignedByteOffset);
            feed_u32(&mut h, e.InputSlotClass.0 as u32);
            feed_u32(&mut h, e.InstanceDataStepRate);
        }
    }
    feed_u32(&mut h, copy.IBStripCutValue.0 as u32);
    feed_u32(&mut h, copy.PrimitiveTopologyType.0 as u32);
    feed_u32(&mut h, copy.NumRenderTargets);
    for f in &copy.RTVFormats {
        feed_u32(&mut h, f.0 as u32);
    }
    feed_u32(&mut h, copy.DSVFormat.0 as u32);
    feed_u32(&mut h, copy.SampleDesc.Count);
    feed_u32(&mut h, copy.SampleDesc.Quality);
    feed_u32(&mut h, copy.NodeMask);
    feed_u32(&mut h, copy.Flags.0 as u32);
    let total_bytes = vs_dxil.len() + ps_dxil.map_or(0, <[u8]>::len) + gs_dxil.map_or(0, <[u8]>::len);
    (h, total_bytes)
}

/// Stream-output declarations contain pointer-backed arrays that are not represented in the
/// graphics blob key. Keep those PSOs out of this cache rather than aliasing distinct layouts.
pub(super) fn graphics_blob_cacheable(requested: bool, desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, gs_readable: bool) -> bool {
    requested
        && desc.StreamOutput.NumEntries == 0
        && desc.StreamOutput.NumStrides == 0
        && (desc.GS.BytecodeLength == 0 || gs_readable)
}

#[cfg(test)]
mod graphics_blob_tests;

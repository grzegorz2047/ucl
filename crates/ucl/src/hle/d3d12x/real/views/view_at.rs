//! Registry, descriptor-count tracking, pinning, and idle fence-gated release for view-by-address
//! textures (`resource_at`, `UCL_VIEW_AT_RELEASE=1`).
//!
//! Lock order:
//! - `VIEW_AT_SWEEP_LOCK` -> `MADE` (strictly outermost: never acquired inside `MADE`, `PAGES`,
//!   `SLOT_WRITES`, or `res_release`)
//! - `TRACKED_SRV_WRITES` / `TRACKED_SRV_LIFETIMES` / `HEAP_LIFETIMES` -> `TRACKED_SRVS` -> `MADE`
//! - `TRACKED_SRV_WRITES` / `GLOBAL_DRAIN` -> `SLOT_WRITES` -> `MADE`
//! - `PAGES` -> `MADE`
//!
//! `MADE` is strictly a leaf lock: never acquire any other UCL lock, never call D3D12
//! creation/`SetName`/OS queries, and never drop an `ID3D12Resource` while holding `MADE`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows_sys::core::GUID;

use super::view_at_key;
use crate::hle::d3d12x::memory_report::Segment;

pub(super) type ViewAtKey = (u64, [u8; 0x38]);

const DEFAULT_IDLE_MS: u64 = 5000;
/// Maximum number of view-at resources released per 2 s sweep tick so each tick stays bounded in
/// `res_release` / `forget_tracked_srvs_locked` / `late_release` latency; the rest carry over.
pub(super) const SWEEP_BATCH_LIMIT: usize = 128;
/// Elevated periodic sweep batch cap when hard over-budget VRAM reclaim is active.
pub(super) const PERIODIC_HARD_SWEEP_BATCH_LIMIT: usize = 512;
/// Shortened periodic/pressure idle threshold (ms) under active local/hard VRAM pressure (1500 ms
/// protects recently used textures at 30+ FPS while letting slow 0.5-2 FPS frames free idle
/// textures after 2 frames instead of stalling 16-32 s).
pub(super) const PERIODIC_HARD_IDLE_MS: u64 = 1500;
/// Minimum presented frames a `view_at` resource must remain untouched before normal periodic
/// sweep releases it (prevents active-frame texture thrash across slow frames and camera turns).
pub(super) const PERIODIC_MIN_IDLE_FRAMES: u64 = 24;
/// Conservative idle age floor (ms) for non-pressure periodic sweeps when under budget.
#[cfg(test)]
pub(super) const PERIODIC_CONSERVATIVE_IDLE_MS: u64 = 2000;
/// Minimum presented frames a `view_at` resource must remain untouched under non-over-budget hard
/// sweeps (e.g. proactive trim while under budget).
pub(super) const HARD_MIN_IDLE_FRAMES: u64 = 16;
/// Minimum presented frames a `view_at` resource must remain untouched under active local
/// over-budget pressure (`local > budget`): never evict a texture used within `< 2` frames.
pub(super) const OVER_BUDGET_MIN_IDLE_FRAMES: u64 = 2;
/// Time-aware idle age (ms) paired with `OVER_BUDGET_MIN_IDLE_FRAMES` under active local
/// over-budget pressure: once idle `>= 2` frames AND `>= 1500 ms`, allow release so 0.5-2 FPS
/// frames free idle VRAM in ~2-4 s instead of stalling 16-32 s.
pub(super) const OVER_BUDGET_TIME_AWARE_IDLE_MS: u64 = 1500;
/// Chunk size used when draining `view_at` resources against a shared pass deadline.
const BOUNDED_PRESSURE_SWEEP_CHUNK: usize = 64;
/// Maximum consecutive zero-release chunks that only deferred `still_named` entries before a
/// bounded sweep stops scanning further into `idle_queue`.
const MAX_DEFERRED_ONLY_CHUNKS: usize = 4;
/// Idle `no descriptor` backlog thresholds above which periodic `sweep_now` lifts the small
/// `128 / 4` incremental throttle even while under budget (preserving conservative idle/frame
/// floors while preventing multi-thousand backlogs from accumulating before budget pressure).
pub(super) const PROACTIVE_BACKLOG_COUNT: usize = 512;
pub(super) const PROACTIVE_BACKLOG_BYTES: u64 = 64 << 20;
/// Wall-clock deadline cap for elevated periodic `sweep_now` passes on the 2 s sampler thread.
const PERIODIC_BACKLOG_DEADLINE: Duration = Duration::from_millis(20);
/// Wall-clock ceiling (seconds) after which stale resources still sweep even if presents are paused
/// (e.g. during a long loading screen).
pub(super) const FRAME_FLOOR_WALL_CEILING: Duration = Duration::from_secs(30);
/// Maximum number of unreferenced view-at resources drained during one `reclaim_under_pressure`
/// pass when the hard reclaim tier is enabled.
pub(in crate::hle::d3d12x) const HARD_PRESSURE_SWEEP_BATCH_LIMIT: usize = 1024;
/// Bounded FIFO history of released keys for `made again after release` churn tracking.
pub(super) const DEFAULT_MAX_RELEASED_KEYS: usize = 32_768;

/// Resolve `(idle_age, max_batch)` for periodic `sweep_now`: when hard over-budget VRAM pressure
/// is active, tighten idle age to at most `PERIODIC_HARD_IDLE_MS` and raise batch cap to
/// `PERIODIC_HARD_SWEEP_BATCH_LIMIT` so unreferenced `view_at` backlogs drain ahead of the
/// residency wall; otherwise preserve the configured `base_idle` and `SWEEP_BATCH_LIMIT`.
pub(super) fn effective_periodic_sweep_policy(base_idle: Duration, hard_active: bool) -> (Duration, usize) {
    if hard_active {
        (
            base_idle.min(Duration::from_millis(PERIODIC_HARD_IDLE_MS)),
            PERIODIC_HARD_SWEEP_BATCH_LIMIT,
        )
    } else {
        (base_idle, SWEEP_BATCH_LIMIT)
    }
}

/// Backlog-aware periodic `sweep_now` policy returning `(idle_age, max_batch, incremental)`:
/// - under active local/hard pressure (`pressure == true`), tighten idle age to at most
///   `PERIODIC_HARD_IDLE_MS`, disable incremental `/4` throttling, and scale the batch cap from
///   `PERIODIC_HARD_SWEEP_BATCH_LIMIT` (512) up to `HARD_PRESSURE_SWEEP_BATCH_LIMIT` (1024) when
///   `idle_len > 512`;
/// - while under budget (`pressure == false`), if an unreferenced `no descriptor` backlog reaches
///   `PROACTIVE_BACKLOG_COUNT` (512) or `PROACTIVE_BACKLOG_BYTES` (64 MiB), keep the conservative
///   `base_idle` and `PERIODIC_MIN_IDLE_FRAMES` floors intact while lifting the batch cap to
///   `PERIODIC_HARD_SWEEP_BATCH_LIMIT` (512) and disabling `/4` throttling so dead backlogs drain
///   before VRAM hits budget;
/// - otherwise keep steady-state `(base_idle, SWEEP_BATCH_LIMIT, inc_enabled)`.
pub(super) fn effective_periodic_sweep_policy_with_backlog(
    base_idle: Duration,
    pressure: bool,
    idle_len: usize,
    no_desc_bytes: u64,
    inc_enabled: bool,
) -> (Duration, usize, bool) {
    if pressure {
        let (idle, base_batch) = effective_periodic_sweep_policy(base_idle, true);
        let max_batch = if idle_len > base_batch {
            HARD_PRESSURE_SWEEP_BATCH_LIMIT
        } else {
            base_batch
        };
        (idle, max_batch, false)
    } else if idle_len >= PROACTIVE_BACKLOG_COUNT || no_desc_bytes >= PROACTIVE_BACKLOG_BYTES {
        (base_idle, PERIODIC_HARD_SWEEP_BATCH_LIMIT, false)
    } else {
        let (idle, max_batch) = effective_periodic_sweep_policy(base_idle, false);
        (idle, max_batch, inc_enabled)
    }
}

/// Resolve the idle cutoff for `sweep_under_pressure`: enforce a floor of
/// `PERIODIC_HARD_IDLE_MS` (1000 ms) so short `vram::HARD_IDLE` (250 ms) callers cannot evict
/// recently used `view_at` textures during slow frames, while still honoring an explicitly
/// shorter `UCL_VIEW_AT_IDLE_MS` override.
pub(super) fn effective_pressure_sweep_idle(base_idle: Duration, requested_idle: Duration) -> Duration {
    base_idle.min(requested_idle.max(Duration::from_millis(PERIODIC_HARD_IDLE_MS)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum BackingKind {
    Committed,
    SmallTex,
    Pages,
}

/// Reasons a view-at resource is permanently pinned (never swept), because a live reference may
/// exist outside `vram::TRACKED_SRVS`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct PinFlags(u8);

impl PinFlags {
    pub(in crate::hle::d3d12x) const NONE: Self = Self(0);
    /// Reached `dev_create_uav_at_x` or `dev_create_uav_x` (`track_srv` does not cover UAVs).
    pub(in crate::hle::d3d12x) const UAV: Self = Self(1 << 0);
    /// Written to a CPU descriptor handle outside `console_heap::slot(cpu)`.
    pub(in crate::hle::d3d12x) const NO_CONSOLE_SLOT: Self = Self(1 << 1);
    /// Written to a console heap slot without a shared-heap descriptor (`slot.shared_srv == 0`).
    pub(in crate::hle::d3d12x) const NON_SHARED_SLOT: Self = Self(1 << 2);
    /// Copied from a tracked shared slot into a non-shared console slot (`dst.shared_srv == 0`).
    pub(in crate::hle::d3d12x) const COPY_NON_SHARED: Self = Self(1 << 3);
    /// Published into `GLOBAL`, but `srv_tsharp_from_desc` returned `None` (skipped `track_srv`).
    pub(in crate::hle::d3d12x) const NO_TSHARP: Self = Self(1 << 4);
    /// Created with `ALLOW_DEPTH_STENCIL` or resolved to a depth twin (`depth_uav::Resolve::Twin`).
    pub(in crate::hle::d3d12x) const DEPTH_TWIN: Self = Self(1 << 5);
    /// Dropped from `TRACKED_SRVS` or copied from a raw-overwritten tracked source while `GLOBAL`
    /// still names the resource.
    pub(in crate::hle::d3d12x) const RAW_OVERWRITE: Self = Self(1 << 6);

    pub(in crate::hle::d3d12x) const fn is_pinned(self) -> bool {
        self.0 != 0
    }

    pub(in crate::hle::d3d12x) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(in crate::hle::d3d12x) const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub(super) const fn is_uav(self) -> bool {
        self.contains(Self::UAV)
    }

    pub(super) const fn is_non_shared(self) -> bool {
        (self.0
            & (Self::NO_CONSOLE_SLOT.0
                | Self::NON_SHARED_SLOT.0
                | Self::COPY_NON_SHARED.0
                | Self::NO_TSHARP.0
                | Self::RAW_OVERWRITE.0))
            != 0
    }

    pub(super) const fn is_twin(self) -> bool {
        self.contains(Self::DEPTH_TWIN)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct HostMemSample {
    pub(super) host_avail: Option<u64>,
    pub(super) proc_commit: Option<u64>,
    pub(super) sys_commit: Option<u64>,
    pub(super) sys_commit_limit: Option<u64>,
}

#[derive(Clone, Debug)]
pub(super) struct ViewAtEntry {
    pub(super) seq: u64,
    pub(super) device: usize,
    pub(super) res: usize,
    /// Materialized underlying reserved/committed resource pointer (0 when not deferred-materialized).
    pub(super) backing_res: usize,
    pub(super) backing: BackingKind,
    pub(super) bytes: u64,
    pub(super) created_at: Instant,
    pub(super) last_hit: Instant,
    /// `present::presents()` frame count at `last_hit`, preventing low-FPS active-frame thrashing.
    pub(super) last_hit_frame: u64,
    pub(super) live_descs: usize,
    /// Exact number of live shared console-heap descriptors (`console_heap::NAMES`) currently
    /// naming this resource. An entry is never idle while `named_descs > 0`, even if buffer/CBV/UAV
    /// overwrites cleared `vram::TRACKED_SRVS` (`live_descs == 0`).
    pub(super) named_descs: usize,
    pub(super) in_flight: usize,
    pub(super) pinned: PinFlags,
    pub(super) seen_hit_after_first_idle: bool,
    pub(super) in_idle_queue: bool,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct RegistryStats {
    pub(super) total_bytes: u64,
    pub(super) committed_bytes: u64,
    pub(super) small_tex_bytes: u64,
    pub(super) pages_bytes: u64,
    pub(super) no_desc_count: usize,
    pub(super) no_desc_bytes: u64,
    /// Unpinned entries with `live_descs == 0` still retained because `console_heap::NAMES` holds
    /// at least one shared-heap descriptor for them (`named_descs > 0`).
    pub(super) still_named_count: usize,
    pub(super) still_named_bytes: u64,
    pub(super) pinned_count: usize,
    pub(super) pinned_uav: usize,
    pub(super) pinned_non_shared: usize,
    pub(super) pinned_twin: usize,
    pub(super) bytes_by_device: HashMap<usize, u64>,
}

impl RegistryStats {
    fn account(&mut self, e: &ViewAtEntry) {
        self.total_bytes = self.total_bytes.saturating_add(e.bytes);
        if e.device != 0 && e.bytes > 0 {
            let slot = self.bytes_by_device.entry(e.device).or_insert(0);
            *slot = slot.saturating_add(e.bytes);
        }
        match e.backing {
            BackingKind::Committed => self.committed_bytes = self.committed_bytes.saturating_add(e.bytes),
            BackingKind::SmallTex => self.small_tex_bytes = self.small_tex_bytes.saturating_add(e.bytes),
            BackingKind::Pages => self.pages_bytes = self.pages_bytes.saturating_add(e.bytes),
        }
        if e.live_descs == 0 && !e.pinned.is_pinned() {
            if e.named_descs == 0 {
                self.no_desc_count += 1;
                self.no_desc_bytes = self.no_desc_bytes.saturating_add(e.bytes);
            } else {
                self.still_named_count += 1;
                self.still_named_bytes = self.still_named_bytes.saturating_add(e.bytes);
            }
        }
        if e.pinned.is_pinned() {
            self.pinned_count += 1;
            if e.pinned.is_uav() {
                self.pinned_uav += 1;
            }
            if e.pinned.is_non_shared() {
                self.pinned_non_shared += 1;
            }
            if e.pinned.is_twin() {
                self.pinned_twin += 1;
            }
        }
    }

    fn unaccount(&mut self, e: &ViewAtEntry) {
        self.total_bytes = self.total_bytes.saturating_sub(e.bytes);
        if e.device != 0 && e.bytes > 0 {
            if let Some(slot) = self.bytes_by_device.get_mut(&e.device) {
                *slot = slot.saturating_sub(e.bytes);
                if *slot == 0 {
                    self.bytes_by_device.remove(&e.device);
                }
            }
        }
        match e.backing {
            BackingKind::Committed => self.committed_bytes = self.committed_bytes.saturating_sub(e.bytes),
            BackingKind::SmallTex => self.small_tex_bytes = self.small_tex_bytes.saturating_sub(e.bytes),
            BackingKind::Pages => self.pages_bytes = self.pages_bytes.saturating_sub(e.bytes),
        }
        if e.live_descs == 0 && !e.pinned.is_pinned() {
            if e.named_descs == 0 {
                self.no_desc_count = self.no_desc_count.saturating_sub(1);
                self.no_desc_bytes = self.no_desc_bytes.saturating_sub(e.bytes);
            } else {
                self.still_named_count = self.still_named_count.saturating_sub(1);
                self.still_named_bytes = self.still_named_bytes.saturating_sub(e.bytes);
            }
        }
        if e.pinned.is_pinned() {
            self.pinned_count = self.pinned_count.saturating_sub(1);
            if e.pinned.is_uav() {
                self.pinned_uav = self.pinned_uav.saturating_sub(1);
            }
            if e.pinned.is_non_shared() {
                self.pinned_non_shared = self.pinned_non_shared.saturating_sub(1);
            }
            if e.pinned.is_twin() {
                self.pinned_twin = self.pinned_twin.saturating_sub(1);
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum LookupHit {
    Hit(usize),
    CachedFailure,
    Miss {
        entries_if_added: usize,
        other_desc: Option<[u8; 0x38]>,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum FinishMiss {
    Inserted(usize),
    Duplicate { winner: usize, duplicate: usize },
    Failed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PagesBreakdown {
    /// Distinct pages owned exclusively by the queried view-at set (releasing it drops `Page.users`
    /// to 0 and parks them idle in `vram`).
    pub(super) exclusive_bytes: u64,
    /// Distinct mapped pages referenced by at least one entry in the queried view-at set (shared
    /// pages across `SAME_VA` entries are counted once, never double-counted).
    pub(super) unique_mapped_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct SweptEntry {
    pub(in crate::hle::d3d12x) res: usize,
    pub(super) backing: BackingKind,
    pub(super) pages_target_key: usize,
    pub(super) bytes: u64,
}

pub(super) struct ViewAtRegistry {
    pub(super) by_key: HashMap<ViewAtKey, ViewAtEntry>,
    pub(super) by_res: HashMap<usize, ViewAtKey>,
    /// Maps a materialized deferred underlying resource handle to its placeholder handle in `by_res`
    /// so `vram` mapped-page updates (`map_levels` / `unmap_levels` / unmap / remap) stay O(1).
    pub(super) by_backing_res: HashMap<usize, usize>,
    /// Live `BackingKind::Pages` entries with `bytes > 0` (`res -> vram pages target key`), so
    /// `status_line` can query exact exclusive/unique page counts outside `MADE` without scanning
    /// all of `by_key`.
    pub(super) mapped_pages_targets: HashMap<usize, usize>,
    /// Ordered index of idle-candidate entries (`is_idle_candidate == true`), keyed by
    /// `(last_hit, seq)` ascending so `take_releasable` stops at the first fresh entry or batch cap.
    pub(super) idle_queue: BTreeMap<(Instant, u64), usize>,
    pub(super) stats: RegistryStats,
    next_seq: u64,
    pub(super) failed: HashSet<ViewAtKey>,
    pub(super) first_desc: HashMap<u64, [u8; 0x38]>,
    pub(super) released_keys: HashMap<ViewAtKey, u64>,
    pub(super) released_keys_order: VecDeque<(u64, ViewAtKey)>,
    next_release_gen: u64,
    pub(super) max_released_keys: usize,
    pub(super) released_count: u64,
    pub(super) released_committed_bytes: u64,
    pub(super) released_small_tex_bytes: u64,
    pub(super) released_pages_excl_bytes: u64,
    pub(super) released_pages_mapped_bytes: u64,
    pub(super) made_again_after_release: u64,
    pub(super) hit_after_first_idle: u64,
    pub(super) hit_after_idle_gap: u64,
    pub(super) sweep_skipped_still_named: u64,
    last_report_released_count: u64,
    last_report_released_total_bytes: u64,
    last_report_made_again: u64,
    last_report_hit_after_first_idle: u64,
    last_report_hit_after_idle_gap: u64,
    last_report_sweep_skipped_still_named: u64,
    last_report_unshadowed_with_writers_count: u64,
    last_report_coherent_downloads_count: u64,
    last_report_coherent_downloads_bytes: u64,
}

impl Default for ViewAtRegistry {
    fn default() -> Self {
        Self::with_released_key_cap(DEFAULT_MAX_RELEASED_KEYS)
    }
}

fn process_epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

impl ViewAtRegistry {
    pub(super) fn with_released_key_cap(max_released_keys: usize) -> Self {
        Self {
            by_key: HashMap::new(),
            by_res: HashMap::new(),
            by_backing_res: HashMap::new(),
            mapped_pages_targets: HashMap::new(),
            idle_queue: BTreeMap::new(),
            stats: RegistryStats::default(),
            next_seq: 1,
            failed: HashSet::new(),
            first_desc: HashMap::new(),
            released_keys: HashMap::new(),
            released_keys_order: VecDeque::new(),
            next_release_gen: 0,
            max_released_keys,
            released_count: 0,
            released_committed_bytes: 0,
            released_small_tex_bytes: 0,
            released_pages_excl_bytes: 0,
            released_pages_mapped_bytes: 0,
            made_again_after_release: 0,
            hit_after_first_idle: 0,
            hit_after_idle_gap: 0,
            sweep_skipped_still_named: 0,
            last_report_released_count: 0,
            last_report_released_total_bytes: 0,
            last_report_made_again: 0,
            last_report_hit_after_first_idle: 0,
            last_report_hit_after_idle_gap: 0,
            last_report_sweep_skipped_still_named: 0,
            last_report_unshadowed_with_writers_count: 0,
            last_report_coherent_downloads_count: 0,
            last_report_coherent_downloads_bytes: 0,
        }
    }

    fn sync_mapped_pages_target(map: &mut HashMap<usize, usize>, entry: &ViewAtEntry) {
        if entry.backing == BackingKind::Pages && entry.bytes > 0 {
            let target_key = if entry.backing_res != 0 { entry.backing_res } else { entry.res };
            map.insert(entry.res, target_key);
        } else {
            map.remove(&entry.res);
        }
    }

    pub(super) fn released_total_bytes(&self) -> u64 {
        self.released_committed_bytes
            .saturating_add(self.released_small_tex_bytes)
            .saturating_add(self.released_pages_excl_bytes)
    }

    pub(super) fn record_swept_pages(&mut self, exclusive_bytes: u64, unique_mapped_bytes: u64) {
        self.released_pages_excl_bytes = self.released_pages_excl_bytes.saturating_add(exclusive_bytes);
        self.released_pages_mapped_bytes = self.released_pages_mapped_bytes.saturating_add(unique_mapped_bytes);
    }

    fn is_idle_candidate(entry: &ViewAtEntry) -> bool {
        entry.res != 0
            && entry.in_flight == 0
            && entry.live_descs == 0
            && entry.named_descs == 0
            && !entry.pinned.is_pinned()
    }

    fn detach_idle(idle_queue: &mut BTreeMap<(Instant, u64), usize>, entry: &mut ViewAtEntry) {
        if entry.in_idle_queue {
            idle_queue.remove(&(entry.last_hit, entry.seq));
            entry.in_idle_queue = false;
        }
    }

    fn attach_idle_if_candidate(
        idle_queue: &mut BTreeMap<(Instant, u64), usize>,
        entry: &mut ViewAtEntry,
    ) {
        if !entry.in_idle_queue && Self::is_idle_candidate(entry) {
            idle_queue.insert((entry.last_hit, entry.seq), entry.res);
            entry.in_idle_queue = true;
        }
    }

    fn record_released_key(&mut self, key: ViewAtKey) {
        if self.max_released_keys == 0 {
            return;
        }
        self.next_release_gen = self.next_release_gen.wrapping_add(1).max(1);
        let gen = self.next_release_gen;
        self.released_keys.insert(key, gen);
        self.released_keys_order.push_back((gen, key));
        while self.released_keys.len() > self.max_released_keys {
            let Some((old_gen, oldest)) = self.released_keys_order.pop_front() else {
                break;
            };
            if self.released_keys.get(&oldest) == Some(&old_gen) {
                self.released_keys.remove(&oldest);
            }
        }
        while let Some(&(front_gen, front_key)) = self.released_keys_order.front() {
            if self.released_keys.get(&front_key) != Some(&front_gen) {
                self.released_keys_order.pop_front();
            } else {
                break;
            }
        }
        if self.released_keys_order.len() > self.max_released_keys.saturating_mul(2) {
            self.released_keys_order
                .retain(|&(g, k)| self.released_keys.get(&k) == Some(&g));
        }
    }

    fn record_hit(
        entry: &mut ViewAtEntry,
        now: Instant,
        idle: Duration,
        take_lease: bool,
        hit_after_first_idle: &mut u64,
        hit_after_idle_gap: &mut u64,
    ) {
        if !entry.seen_hit_after_first_idle && now.saturating_duration_since(entry.created_at) >= idle {
            entry.seen_hit_after_first_idle = true;
            *hit_after_first_idle = hit_after_first_idle.saturating_add(1);
        }
        if now.saturating_duration_since(entry.last_hit) >= idle {
            *hit_after_idle_gap = hit_after_idle_gap.saturating_add(1);
        }
        entry.last_hit = entry.last_hit.max(now);
        entry.last_hit_frame = entry.last_hit_frame.max(super::super::super::present::presents());
        if take_lease {
            entry.in_flight = entry.in_flight.saturating_add(1);
        }
    }

    /// Switch-off fast lookup: no `Instant::now()`, no `record_hit`, no idle-queue work.
    pub(super) fn lookup_hit_untracked(&self, key: &ViewAtKey) -> LookupHit {
        if let Some(entry) = self.by_key.get(key) {
            return LookupHit::Hit(entry.res);
        }
        if self.failed.contains(key) {
            return LookupHit::CachedFailure;
        }
        LookupHit::Miss {
            entries_if_added: self.by_key.len() + 1,
            other_desc: self.first_desc.get(&key.0).copied(),
        }
    }

    /// Switch-off miss completion: still resolves double-miss races without leaking either
    /// resource, but avoids `Instant::now()`, idle-queue, and attribution bookkeeping.
    pub(super) fn finish_miss_untracked(
        &mut self,
        key: ViewAtKey,
        device: usize,
        res: usize,
    ) -> FinishMiss {
        if let Some(winner) = self.by_key.get(&key) {
            let winner_res = winner.res;
            if res != 0 && res != winner_res {
                return FinishMiss::Duplicate {
                    winner: winner_res,
                    duplicate: res,
                };
            }
            return FinishMiss::Inserted(winner_res);
        }
        if res == 0 {
            self.failed.insert(key);
            self.first_desc.entry(key.0).or_insert(key.1);
            return FinishMiss::Failed;
        }
        self.failed.remove(&key);
        let epoch = process_epoch();
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        let entry = ViewAtEntry {
            seq,
            device,
            res,
            backing_res: 0,
            backing: BackingKind::Committed,
            bytes: 0,
            created_at: epoch,
            last_hit: epoch,
            last_hit_frame: 0,
            live_descs: 0,
            named_descs: 0,
            in_flight: 0,
            pinned: PinFlags::NONE,
            seen_hit_after_first_idle: false,
            in_idle_queue: false,
        };
        self.by_key.insert(key, entry);
        self.by_res.insert(res, key);
        self.first_desc.entry(key.0).or_insert(key.1);
        FinishMiss::Inserted(res)
    }

    pub(super) fn lookup_hit(
        &mut self,
        key: &ViewAtKey,
        now: Instant,
        idle: Duration,
        take_lease: bool,
        pin_on_hit: PinFlags,
    ) -> LookupHit {
        if let Some(entry) = self.by_key.get_mut(key) {
            Self::detach_idle(&mut self.idle_queue, entry);
            if pin_on_hit.is_pinned() {
                self.stats.unaccount(entry);
                entry.pinned = entry.pinned.union(pin_on_hit);
                self.stats.account(entry);
            }
            Self::record_hit(
                entry,
                now,
                idle,
                take_lease,
                &mut self.hit_after_first_idle,
                &mut self.hit_after_idle_gap,
            );
            Self::attach_idle_if_candidate(&mut self.idle_queue, entry);
            return LookupHit::Hit(entry.res);
        }
        if self.failed.contains(key) {
            return LookupHit::CachedFailure;
        }
        LookupHit::Miss {
            entries_if_added: self.by_key.len() + 1,
            other_desc: self.first_desc.get(&key.0).copied(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_miss(
        &mut self,
        key: ViewAtKey,
        device: usize,
        res: usize,
        backing: BackingKind,
        bytes: u64,
        initial_pins: PinFlags,
        now: Instant,
        idle: Duration,
        take_lease: bool,
    ) -> FinishMiss {
        // Re-check under the lock to resolve double-miss races without leaking either resource.
        if let Some(winner) = self.by_key.get_mut(&key) {
            Self::detach_idle(&mut self.idle_queue, winner);
            if initial_pins.is_pinned() {
                self.stats.unaccount(winner);
                winner.pinned = winner.pinned.union(initial_pins);
                self.stats.account(winner);
            }
            Self::record_hit(
                winner,
                now,
                idle,
                take_lease,
                &mut self.hit_after_first_idle,
                &mut self.hit_after_idle_gap,
            );
            Self::attach_idle_if_candidate(&mut self.idle_queue, winner);
            let winner_res = winner.res;
            if res != 0 && res != winner_res {
                return FinishMiss::Duplicate {
                    winner: winner_res,
                    duplicate: res,
                };
            }
            return FinishMiss::Inserted(winner_res);
        }
        if res == 0 {
            self.failed.insert(key);
            self.first_desc.entry(key.0).or_insert(key.1);
            return FinishMiss::Failed;
        }
        self.failed.remove(&key);
        if self.released_keys.remove(&key).is_some() {
            self.made_again_after_release = self.made_again_after_release.saturating_add(1);
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        let mut entry = ViewAtEntry {
            seq,
            device,
            res,
            backing_res: 0,
            backing,
            bytes,
            created_at: now,
            last_hit: now,
            last_hit_frame: super::super::super::present::presents(),
            live_descs: 0,
            named_descs: 0,
            in_flight: usize::from(take_lease),
            pinned: initial_pins,
            seen_hit_after_first_idle: false,
            in_idle_queue: false,
        };
        self.stats.account(&entry);
        Self::sync_mapped_pages_target(&mut self.mapped_pages_targets, &entry);
        Self::attach_idle_if_candidate(&mut self.idle_queue, &mut entry);
        self.by_key.insert(key, entry);
        self.by_res.insert(res, key);
        self.first_desc.entry(key.0).or_insert(key.1);
        FinishMiss::Inserted(res)
    }

    pub(super) fn release_in_flight(&mut self, res: usize) {
        if let Some(key) = self.by_res.get(&res).copied() {
            if let Some(entry) = self.by_key.get_mut(&key) {
                Self::detach_idle(&mut self.idle_queue, entry);
                entry.in_flight = entry.in_flight.saturating_sub(1);
                Self::attach_idle_if_candidate(&mut self.idle_queue, entry);
            }
        }
    }

    pub(super) fn adjust_descs(&mut self, deltas: &[(usize, isize)]) {
        for &(res, delta) in deltas {
            if delta == 0 || res == 0 {
                continue;
            }
            let Some(key) = self.by_res.get(&res).copied() else {
                continue;
            };
            let Some(entry) = self.by_key.get_mut(&key) else {
                continue;
            };
            Self::detach_idle(&mut self.idle_queue, entry);
            self.stats.unaccount(entry);
            if delta > 0 {
                entry.live_descs = entry.live_descs.saturating_add(delta as usize);
            } else {
                entry.live_descs = entry.live_descs.saturating_sub(delta.unsigned_abs());
            }
            self.stats.account(entry);
            Self::attach_idle_if_candidate(&mut self.idle_queue, entry);
        }
    }

    pub(super) fn adjust_named_descs(&mut self, deltas: &[(usize, isize)], now: Instant) {
        for &(res, delta) in deltas {
            if delta == 0 || res == 0 {
                continue;
            }
            let Some(key) = self.by_res.get(&res).copied() else {
                continue;
            };
            let Some(entry) = self.by_key.get_mut(&key) else {
                continue;
            };
            Self::detach_idle(&mut self.idle_queue, entry);
            self.stats.unaccount(entry);
            let prev_named = entry.named_descs;
            if delta > 0 {
                entry.named_descs = entry.named_descs.saturating_add(delta as usize);
            } else {
                entry.named_descs = entry.named_descs.saturating_sub(delta.unsigned_abs());
            }
            // Give the entry a full idle window AFTER its last shared-heap descriptor stops naming it.
            if prev_named > 0 && entry.named_descs == 0 {
                entry.last_hit = entry.last_hit.max(now);
                entry.last_hit_frame =
                    entry.last_hit_frame.max(super::super::super::present::presents());
            }
            self.stats.account(entry);
            Self::attach_idle_if_candidate(&mut self.idle_queue, entry);
        }
    }

    pub(super) fn pin(&mut self, res: usize, flags: PinFlags) {
        if res == 0 || !flags.is_pinned() {
            return;
        }
        if let Some(key) = self.by_res.get(&res).copied() {
            if let Some(entry) = self.by_key.get_mut(&key) {
                let next = entry.pinned.union(flags);
                if next != entry.pinned {
                    Self::detach_idle(&mut self.idle_queue, entry);
                    self.stats.unaccount(entry);
                    entry.pinned = next;
                    self.stats.account(entry);
                }
            }
        }
    }

    pub(super) fn note_materialized(
        &mut self,
        res: usize,
        backing_res: usize,
        committed: bool,
        bytes: u64,
    ) {
        if res == 0 {
            return;
        }
        if let Some(key) = self.by_res.get(&res).copied() {
            if let Some(entry) = self.by_key.get_mut(&key) {
                self.stats.unaccount(entry);
                if entry.backing_res != 0 && entry.backing_res != backing_res {
                    self.by_backing_res.remove(&entry.backing_res);
                }
                entry.backing = if committed { BackingKind::Committed } else { BackingKind::Pages };
                entry.bytes = bytes;
                entry.backing_res = if backing_res != res { backing_res } else { 0 };
                if entry.backing_res != 0 {
                    self.by_backing_res.insert(entry.backing_res, res);
                }
                Self::sync_mapped_pages_target(&mut self.mapped_pages_targets, entry);
                self.stats.account(entry);
            }
        }
    }

    pub(super) fn note_pages_bytes(&mut self, res_or_backing: usize, bytes: u64) {
        if res_or_backing == 0 {
            return;
        }
        let res = if self.by_res.contains_key(&res_or_backing) {
            res_or_backing
        } else if let Some(&placeholder) = self.by_backing_res.get(&res_or_backing) {
            placeholder
        } else {
            return;
        };
        if let Some(key) = self.by_res.get(&res).copied() {
            if let Some(entry) = self.by_key.get_mut(&key) {
                if entry.backing == BackingKind::Pages && entry.bytes != bytes {
                    self.stats.unaccount(entry);
                    entry.bytes = bytes;
                    Self::sync_mapped_pages_target(&mut self.mapped_pages_targets, entry);
                    self.stats.account(entry);
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn releasable(entry: &ViewAtEntry, now: Instant, idle: Duration) -> bool {
        Self::releasable_with_policy(entry, now, idle, 0, 0, false)
    }

    #[cfg(test)]
    pub(super) fn releasable_with_frames(
        entry: &ViewAtEntry,
        now: Instant,
        idle: Duration,
        now_frame: u64,
        min_idle_frames: u64,
    ) -> bool {
        Self::releasable_with_policy(entry, now, idle, now_frame, min_idle_frames, false)
    }

    /// Time-aware frame-floor check:
    /// - under budget (`over_budget == false`), requires the full `min_idle_frames` floor (or the
    ///   30 s paused-present `FRAME_FLOOR_WALL_CEILING`);
    /// - under active local over-budget pressure (`over_budget == true`), allows release once
    ///   `frames_idle >= 2 && elapsed >= 1500 ms` so slow 0.5-2 FPS frames reclaim idle textures
    ///   in ~2-4 s instead of stalling 16-32 s, while never evicting textures used `< 2` frames
    ///   or `< 1500 ms` ago (including at 30+ FPS).
    pub(super) fn frame_floor_satisfied(
        elapsed: Duration,
        now_frame: u64,
        last_hit_frame: u64,
        min_idle_frames: u64,
        over_budget: bool,
    ) -> bool {
        if min_idle_frames == 0 || now_frame == 0 {
            return true;
        }
        if elapsed >= FRAME_FLOOR_WALL_CEILING {
            return true;
        }
        let frames_idle = now_frame.saturating_sub(last_hit_frame);
        if frames_idle >= min_idle_frames {
            return true;
        }
        over_budget
            && frames_idle >= OVER_BUDGET_MIN_IDLE_FRAMES
            && elapsed >= Duration::from_millis(OVER_BUDGET_TIME_AWARE_IDLE_MS)
    }

    pub(super) fn releasable_with_policy(
        entry: &ViewAtEntry,
        now: Instant,
        idle: Duration,
        now_frame: u64,
        min_idle_frames: u64,
        over_budget: bool,
    ) -> bool {
        if !Self::is_idle_candidate(entry) {
            return false;
        }
        let elapsed = now.saturating_duration_since(entry.last_hit);
        if elapsed < idle {
            return false;
        }
        Self::frame_floor_satisfied(
            elapsed,
            now_frame,
            entry.last_hit_frame,
            min_idle_frames,
            over_budget,
        )
    }

    /// Peek up to `max_batch` oldest eligible idle entries `(res, seq)` without mutating `MADE`,
    /// so callers can verify `console_heap::is_named(res)` strictly outside `MADE`.
    #[cfg(test)]
    pub(super) fn peek_releasable(
        &self,
        now: Instant,
        idle: Duration,
        max_batch: usize,
    ) -> Vec<(usize, u64)> {
        self.peek_releasable_with_policy(now, idle, 0, 0, false, max_batch)
    }

    #[cfg(test)]
    pub(super) fn peek_releasable_with_frames(
        &self,
        now: Instant,
        idle: Duration,
        now_frame: u64,
        min_idle_frames: u64,
        max_batch: usize,
    ) -> Vec<(usize, u64)> {
        self.peek_releasable_with_policy(now, idle, now_frame, min_idle_frames, false, max_batch)
    }

    pub(super) fn peek_releasable_with_policy(
        &self,
        now: Instant,
        idle: Duration,
        now_frame: u64,
        min_idle_frames: u64,
        over_budget: bool,
        max_batch: usize,
    ) -> Vec<(usize, u64)> {
        if !over_budget {
            let mut out = Vec::new();
            let scan_cap = max_batch.saturating_mul(4).max(max_batch);
            let mut scanned = 0usize;
            for (&(last_hit, seq), &res) in &self.idle_queue {
                if out.len() >= max_batch || scanned >= scan_cap {
                    break;
                }
                let elapsed = now.saturating_duration_since(last_hit);
                if elapsed < idle {
                    break;
                }
                scanned += 1;
                if min_idle_frames > 0 && now_frame > 0 && elapsed < FRAME_FLOOR_WALL_CEILING {
                    let frame_ok = self
                        .by_res
                        .get(&res)
                        .and_then(|key| self.by_key.get(key))
                        .is_some_and(|e| {
                            Self::frame_floor_satisfied(
                                elapsed,
                                now_frame,
                                e.last_hit_frame,
                                min_idle_frames,
                                false,
                            )
                        });
                    if !frame_ok {
                        continue;
                    }
                }
                out.push((res, seq));
            }
            return out;
        }

        // Under active over-budget VRAM pressure, prioritize eligible materialized (`bytes > 0`)
        // idle textures oldest-first ahead of `0`-byte unmaterialized placeholders so bounded
        // pressure sweeps reclaim real VRAM/L0 bytes immediately instead of choking on placeholders.
        let scan_cap = max_batch.saturating_mul(8).max(max_batch);
        let mut backed = Vec::new();
        let mut zero_bytes = Vec::new();
        let mut scanned = 0usize;
        for (&(last_hit, seq), &res) in &self.idle_queue {
            if backed.len() >= max_batch || scanned >= scan_cap {
                break;
            }
            let elapsed = now.saturating_duration_since(last_hit);
            if elapsed < idle {
                break;
            }
            scanned += 1;
            let entry = self.by_res.get(&res).and_then(|key| self.by_key.get(key));
            if min_idle_frames > 0 && now_frame > 0 && elapsed < FRAME_FLOOR_WALL_CEILING {
                let frame_ok = entry.is_some_and(|e| {
                    Self::frame_floor_satisfied(
                        elapsed,
                        now_frame,
                        e.last_hit_frame,
                        min_idle_frames,
                        true,
                    )
                });
                if !frame_ok {
                    continue;
                }
            }
            if entry.is_some_and(|e| e.bytes > 0) {
                backed.push((res, seq));
            } else if backed.len() + zero_bytes.len() < max_batch {
                zero_bytes.push((res, seq));
            }
        }
        let rem = max_batch.saturating_sub(backed.len());
        if rem > 0 {
            backed.extend(zero_bytes.into_iter().take(rem));
        }
        backed
    }

    /// Commit a 2-step sweep: record & defer any candidates caught as still named in
    /// `console_heap::NAMES`, and remove/return confirmed-unnamed candidates that are still
    /// `releasable` at the exact same `seq`.
    #[cfg(test)]
    pub(super) fn commit_releasable(
        &mut self,
        now: Instant,
        idle: Duration,
        ready: &[(usize, u64)],
        still_named: &[(usize, u64)],
    ) -> Vec<SweptEntry> {
        self.commit_releasable_with_policy(now, idle, 0, 0, false, ready, still_named)
    }

    #[cfg(test)]
    pub(super) fn commit_releasable_with_frames(
        &mut self,
        now: Instant,
        idle: Duration,
        now_frame: u64,
        min_idle_frames: u64,
        ready: &[(usize, u64)],
        still_named: &[(usize, u64)],
    ) -> Vec<SweptEntry> {
        self.commit_releasable_with_policy(now, idle, now_frame, min_idle_frames, false, ready, still_named)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_releasable_with_policy(
        &mut self,
        now: Instant,
        idle: Duration,
        now_frame: u64,
        min_idle_frames: u64,
        over_budget: bool,
        ready: &[(usize, u64)],
        still_named: &[(usize, u64)],
    ) -> Vec<SweptEntry> {
        for &(res, seq) in still_named {
            let Some(key) = self.by_res.get(&res).copied() else {
                continue;
            };
            let Some(entry) = self.by_key.get_mut(&key) else {
                continue;
            };
            if entry.seq != seq {
                continue;
            }
            self.sweep_skipped_still_named = self.sweep_skipped_still_named.saturating_add(1);
            Self::detach_idle(&mut self.idle_queue, entry);
            entry.last_hit = entry.last_hit.max(now);
            entry.last_hit_frame =
                entry.last_hit_frame.max(super::super::super::present::presents());
            Self::attach_idle_if_candidate(&mut self.idle_queue, entry);
        }
        let mut out = Vec::new();
        for &(res, seq) in ready {
            let Some(key) = self.by_res.get(&res).copied() else {
                continue;
            };
            let still_ready = self.by_key.get(&key).is_some_and(|e| {
                e.seq == seq
                    && Self::releasable_with_policy(
                        e,
                        now,
                        idle,
                        now_frame,
                        min_idle_frames,
                        over_budget,
                    )
            });
            if !still_ready {
                continue;
            }
            self.by_res.remove(&res);
            if let Some(mut entry) = self.by_key.remove(&key) {
                Self::detach_idle(&mut self.idle_queue, &mut entry);
                if entry.backing_res != 0 {
                    self.by_backing_res.remove(&entry.backing_res);
                }
                self.mapped_pages_targets.remove(&entry.res);
                self.stats.unaccount(&entry);
                self.record_released_key(key);
                self.released_count = self.released_count.saturating_add(1);
                match entry.backing {
                    BackingKind::Committed => {
                        self.released_committed_bytes =
                            self.released_committed_bytes.saturating_add(entry.bytes);
                    }
                    BackingKind::SmallTex => {
                        self.released_small_tex_bytes =
                            self.released_small_tex_bytes.saturating_add(entry.bytes);
                    }
                    BackingKind::Pages => {}
                }
                let pages_target_key =
                    if entry.backing_res != 0 { entry.backing_res } else { entry.res };
                out.push(SweptEntry {
                    res: entry.res,
                    backing: entry.backing,
                    pages_target_key,
                    bytes: entry.bytes,
                });
            }
        }
        out
    }

    /// Pop up to `max_batch` oldest eligible idle entries from the ordered idle queue and return
    /// their sweep descriptors so the caller can query exclusive pages and release them strictly
    /// outside every UCL lock.
    #[cfg(test)]
    pub(super) fn take_releasable(
        &mut self,
        now: Instant,
        idle: Duration,
        max_batch: usize,
    ) -> Vec<SweptEntry> {
        let ready = self.peek_releasable(now, idle, max_batch);
        self.commit_releasable(now, idle, &ready, &[])
    }

    pub(super) fn live_bytes_for(&self, device: usize) -> u64 {
        if device == 0 {
            self.stats.total_bytes
        } else {
            self.stats.bytes_by_device.get(&device).copied().unwrap_or(0)
        }
    }

    pub(super) fn format_status_line(
        &mut self,
        local: Option<Segment>,
        host: HostMemSample,
        pages_live: PagesBreakdown,
        coherent: super::super::super::title_textures::CoherentDownloadStats,
    ) -> String {
        let released_total = self.released_total_bytes();
        let dr = self.released_count.saturating_sub(self.last_report_released_count);
        // Delta of rounded MB totals (so printed `curr_mb - prev_mb == +dm_mb` across sub-MB steps).
        let dm_mb = (released_total >> 20).saturating_sub(self.last_report_released_total_bytes >> 20);
        let dx = self.made_again_after_release.saturating_sub(self.last_report_made_again);
        let dh1 = self.hit_after_first_idle.saturating_sub(self.last_report_hit_after_first_idle);
        let dh2 = self.hit_after_idle_gap.saturating_sub(self.last_report_hit_after_idle_gap);
        let d_skip = self
            .sweep_skipped_still_named
            .saturating_sub(self.last_report_sweep_skipped_still_named);
        let du = coherent
            .unshadowed_with_writers_count
            .saturating_sub(self.last_report_unshadowed_with_writers_count);
        let dc = coherent
            .coherent_download_writes_count
            .saturating_sub(self.last_report_coherent_downloads_count);
        let dc_mb = (coherent.coherent_download_writes_bytes >> 20)
            .saturating_sub(self.last_report_coherent_downloads_bytes >> 20);

        self.last_report_released_count = self.released_count;
        self.last_report_released_total_bytes = released_total;
        self.last_report_made_again = self.made_again_after_release;
        self.last_report_hit_after_first_idle = self.hit_after_first_idle;
        self.last_report_hit_after_idle_gap = self.hit_after_idle_gap;
        self.last_report_sweep_skipped_still_named = self.sweep_skipped_still_named;
        self.last_report_unshadowed_with_writers_count = coherent.unshadowed_with_writers_count;
        self.last_report_coherent_downloads_count = coherent.coherent_download_writes_count;
        self.last_report_coherent_downloads_bytes = coherent.coherent_download_writes_bytes;

        let local_part = match local {
            Some(seg) => {
                let l_mb = seg.usage >> 20;
                let b_mb = seg.budget >> 20;
                let o_mb = (l_mb as i64) - ((b_mb as i64) - 256);
                format!("local {l_mb} MB, os budget {b_mb} MB, over {o_mb} MB")
            }
            None => "local ? MB, os budget ? MB, over ? MB".to_string(),
        };
        let host_part = match host.host_avail {
            Some(avail) => format!("host avail {} MB", avail >> 20),
            None => "host avail ? MB".to_string(),
        };
        let proc_commit_part = match host.proc_commit {
            Some(commit) => format!("proc commit {} MB", commit >> 20),
            None => "proc commit ? MB".to_string(),
        };
        let sys_commit_part = match (host.sys_commit, host.sys_commit_limit) {
            (Some(used), Some(limit)) => format!("sys commit {}/{} MB", used >> 20, limit >> 20),
            (Some(used), None) => format!("sys commit {} MB", used >> 20),
            _ => "sys commit ? MB".to_string(),
        };

        let live_total_bytes = self
            .stats
            .committed_bytes
            .saturating_add(self.stats.small_tex_bytes)
            .saturating_add(pages_live.unique_mapped_bytes);

        format!(
            "view-at: resources {} / {} MB (committed {}, small-tex units {}, pages {}/{} MB excl/mapped), no descriptor {} / {} MB, pinned {} (uav {}, non-shared {}, twin {}), released {} (+{}) / {} MB (+{}) [committed {}, small-tex units {}, pages idle/mapped {}/{} MB], made again after release {} (+{}), hit>idle {} (+{}) gap {} (+{}), skipped: still named {} / {} MB (sweep {} (+{})), unshadowed with writers {} (+{}) ({} B), coherent downloads {} (+{}) / {} MB (+{}); {local_part}, {host_part}, {proc_commit_part}, {sys_commit_part}",
            self.by_key.len(),
            live_total_bytes >> 20,
            self.stats.committed_bytes >> 20,
            self.stats.small_tex_bytes >> 20,
            pages_live.exclusive_bytes >> 20,
            pages_live.unique_mapped_bytes >> 20,
            self.stats.no_desc_count,
            self.stats.no_desc_bytes >> 20,
            self.stats.pinned_count,
            self.stats.pinned_uav,
            self.stats.pinned_non_shared,
            self.stats.pinned_twin,
            self.released_count,
            dr,
            released_total >> 20,
            dm_mb,
            self.released_committed_bytes >> 20,
            self.released_small_tex_bytes >> 20,
            self.released_pages_excl_bytes >> 20,
            self.released_pages_mapped_bytes >> 20,
            self.made_again_after_release,
            dx,
            self.hit_after_first_idle,
            dh1,
            self.hit_after_idle_gap,
            dh2,
            self.stats.still_named_count,
            self.stats.still_named_bytes >> 20,
            self.sweep_skipped_still_named,
            d_skip,
            coherent.unshadowed_with_writers_count,
            du,
            coherent.unshadowed_with_writers_bytes,
            coherent.coherent_download_writes_count,
            dc,
            coherent.coherent_download_writes_bytes >> 20,
            dc_mb,
        )
    }

    #[cfg(test)]
    pub(super) fn assert_invariants(&self) {
        let mut recomputed = RegistryStats::default();
        let mut expected_idle = 0usize;
        let mut expected_mapped_pages = 0usize;
        assert_eq!(self.by_key.len(), self.by_res.len());
        for (key, e) in &self.by_key {
            assert_eq!(self.by_res.get(&e.res), Some(key));
            if e.backing_res != 0 {
                assert_eq!(self.by_backing_res.get(&e.backing_res), Some(&e.res));
            }
            if e.backing == BackingKind::Pages && e.bytes > 0 {
                let expected_target = if e.backing_res != 0 { e.backing_res } else { e.res };
                assert_eq!(self.mapped_pages_targets.get(&e.res), Some(&expected_target));
                expected_mapped_pages += 1;
            } else {
                assert!(!self.mapped_pages_targets.contains_key(&e.res));
            }
            recomputed.account(e);
            if e.in_idle_queue {
                assert!(Self::is_idle_candidate(e));
                assert_eq!(self.idle_queue.get(&(e.last_hit, e.seq)), Some(&e.res));
                expected_idle += 1;
            }
        }
        assert_eq!(self.mapped_pages_targets.len(), expected_mapped_pages);
        assert_eq!(self.idle_queue.len(), expected_idle);
        assert_eq!(self.stats, recomputed);
        assert!(self.released_keys.len() <= self.max_released_keys);
        assert!(self.released_keys_order.len() <= self.max_released_keys.saturating_mul(2).max(1));
    }
}

// ---------------------------------------------------------------------------------------
// Env switches & Wine guard
// ---------------------------------------------------------------------------------------

pub(super) fn parse_flag_env(raw: Option<&str>, under_wine: bool) -> bool {
    !under_wine && raw.is_some_and(|v| v.trim() == "1")
}

pub(super) fn parse_idle_ms(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(DEFAULT_IDLE_MS)
}

pub(super) const fn active_with(requested: bool, srv_ok: bool, late_ok: bool) -> bool {
    requested && srv_ok && late_ok
}

#[cfg(test)]
thread_local! {
    static TEST_ACTIVE_OVERRIDE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static TEST_NAME_OVERRIDE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static TEST_IDLE_MS_OVERRIDE: std::cell::Cell<u64> = const { std::cell::Cell::new(u64::MAX) };
}

fn env_requested() -> bool {
    #[cfg(test)]
    match TEST_ACTIVE_OVERRIDE.with(std::cell::Cell::get) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_flag_env(
            std::env::var("UCL_VIEW_AT_RELEASE").ok().as_deref(),
            crate::util::under_wine(),
        )
    })
}

/// Whether `UCL_VIEW_AT_RELEASE=1` is active (not under Wine AND both `srv_tracking_enabled()`
/// and `late_release::enabled()` are true). Logs one warning and acts as a no-op if requested
/// without prerequisites.
pub(in crate::hle::d3d12x) fn active() -> bool {
    if !env_requested() {
        return false;
    }
    let srv_ok = super::super::super::vram::srv_tracking_enabled();
    let late_ok = super::super::super::late_release::enabled();
    if active_with(true, srv_ok, late_ok) {
        return true;
    }
    static WARNED: Once = Once::new();
    WARNED.call_once(|| {
        crate::xlog_warn!(
            "D3D12.X: UCL_VIEW_AT_RELEASE=1 ignored (requires srv_tracking_enabled()={srv_ok} and late_release::enabled()={late_ok})"
        );
    });
    false
}

pub(super) fn idle_duration() -> Duration {
    #[cfg(test)]
    {
        let ov = TEST_IDLE_MS_OVERRIDE.with(std::cell::Cell::get);
        if ov != u64::MAX {
            return Duration::from_millis(ov);
        }
    }
    static MS: OnceLock<u64> = OnceLock::new();
    let ms = *MS.get_or_init(|| parse_idle_ms(std::env::var("UCL_VIEW_AT_IDLE_MS").ok().as_deref()));
    Duration::from_millis(ms)
}

fn name_released() -> bool {
    #[cfg(test)]
    match TEST_NAME_OVERRIDE.with(std::cell::Cell::get) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_flag_env(
            std::env::var("UCL_VIEW_AT_NAME").ok().as_deref(),
            crate::util::under_wine(),
        )
    })
}

pub fn sampler_enabled() -> bool {
    active()
}

// ---------------------------------------------------------------------------------------
// Global leaf-locked registry & RAII in-flight lease
// ---------------------------------------------------------------------------------------

static MADE: Mutex<Option<ViewAtRegistry>> = Mutex::new(None);
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static SAME_VA: AtomicU64 = AtomicU64::new(0);

/// Holds `entry.in_flight += 1` from `resource_at_pinned` return until the caller finishes writing
/// its descriptor and calling `track_srv_with_lease` (or pinning), preventing a concurrent sweep
/// from releasing the resource in that window.
pub(super) struct ViewAtLease {
    res: usize,
    leased: bool,
}

impl ViewAtLease {
    fn empty() -> Self {
        Self { res: 0, leased: false }
    }

    pub(super) fn raw(&self) -> *mut c_void {
        self.res as *mut c_void
    }

    pub(super) fn is_leased_for(&self, res: usize) -> bool {
        self.leased && self.res != 0 && self.res == res
    }

    pub(super) fn disarm(&mut self) {
        self.leased = false;
    }
}

impl Drop for ViewAtLease {
    fn drop(&mut self) {
        if self.leased && self.res != 0 {
            if let Some(reg) = MADE.lock().unwrap().as_mut() {
                reg.release_in_flight(self.res);
            }
        }
    }
}

/// Classify a newly created view-at resource's backing kind and current mapped video-memory bytes.
/// Called strictly OUTSIDE `MADE` so `MADE` stays a pure leaf lock.
unsafe fn classify_backing(dev_raw: *mut c_void, res: usize) -> (BackingKind, u64) {
    if res == 0 {
        return (BackingKind::Committed, 0);
    }
    if let Some(bytes) = super::super::super::small_tex::placed_bytes_of(res) {
        return (BackingKind::SmallTex, bytes);
    }
    if super::super::super::vram::is_small_tex_deferred(res) {
        let bytes = super::super::super::vram::deferred_materialized_backing_of(res)
            .map_or(0, |(_, b)| b);
        return (BackingKind::SmallTex, bytes);
    }
    if super::super::super::vram::is_deferred(res) {
        if let Some((committed, bytes)) = super::super::super::vram::deferred_materialized_backing_of(res) {
            return (
                if committed { BackingKind::Committed } else { BackingKind::Pages },
                bytes,
            );
        }
        let kind = if super::super::super::vram::is_small_deferred(res) {
            BackingKind::Committed
        } else {
            BackingKind::Pages
        };
        return (kind, 0);
    }
    if super::super::super::vram::is_placed_texture(res) {
        let bytes = super::super::super::vram::target_pages_bytes_of(res).unwrap_or(0);
        return (BackingKind::Pages, bytes);
    }
    let bytes = super::super::committed_default_bytes_of(res).unwrap_or_else(|| {
        let dev = ID3D12Device::from_raw_borrowed(&dev_raw);
        let res_ptr = res as *mut c_void;
        let r = ID3D12Resource::from_raw_borrowed(&res_ptr);
        match (dev, r) {
            (Some(d), Some(r)) => {
                let desc = r.GetDesc();
                let sz = d.GetResourceAllocationInfo(0, &[desc]).SizeInBytes;
                if sz != u64::MAX { sz } else { 0 }
            }
            _ => 0,
        }
    });
    (BackingKind::Committed, bytes)
}

/// The texture a view by address describes: `desc` (a resource desc) placed at `va`, made once
/// per address and desc – titles make views of the same memory again and again.
///
/// When `pin_on_hit` is non-empty (e.g. `PinFlags::UAV` from `dev_create_uav_at_x`), the pin is
/// applied atomically inside the same `MADE` lock acquisition and no `in_flight` lease is needed.
pub(super) unsafe fn resource_at_pinned(
    this: *mut c_void,
    desc: *const u8,
    va: u64,
    pin_on_hit: PinFlags,
) -> ViewAtLease {
    if desc.is_null() || va == 0 || !crate::gpu::shader::readable(desc as usize, 0x38) {
        return ViewAtLease::empty();
    }
    let x = view_at_key((desc as *const [u8; 0x38]).read_unaligned());
    let key: ViewAtKey = (va, x);
    let release_on = active();
    let take_lease = release_on && !pin_on_hit.is_pinned();

    let (entries, other, idle) = if !release_on {
        let mut made = MADE.lock().unwrap();
        let reg = made.get_or_insert_with(ViewAtRegistry::default);
        match reg.lookup_hit_untracked(&key) {
            LookupHit::Hit(r) => {
                HITS.fetch_add(1, Ordering::Relaxed);
                drop(made);
                super::super::super::title_textures::revive_on_view_at_hit(r, &x);
                return ViewAtLease { res: r, leased: false };
            }
            LookupHit::CachedFailure => {
                HITS.fetch_add(1, Ordering::Relaxed);
                return ViewAtLease::empty();
            }
            LookupHit::Miss { entries_if_added, other_desc } => {
                (entries_if_added, other_desc, Duration::from_millis(DEFAULT_IDLE_MS))
            }
        }
    } else {
        let idle = idle_duration();
        let now = Instant::now();
        let mut made = MADE.lock().unwrap();
        let reg = made.get_or_insert_with(ViewAtRegistry::default);
        match reg.lookup_hit(&key, now, idle, take_lease, pin_on_hit) {
            LookupHit::Hit(r) => {
                HITS.fetch_add(1, Ordering::Relaxed);
                drop(made);
                super::super::super::title_textures::revive_on_view_at_hit(r, &x);
                return ViewAtLease { res: r, leased: take_lease };
            }
            LookupHit::CachedFailure => {
                HITS.fetch_add(1, Ordering::Relaxed);
                return ViewAtLease::empty();
            }
            LookupHit::Miss { entries_if_added, other_desc } => (entries_if_added, other_desc, idle),
        }
    };

    let misses = MISSES.fetch_add(1, Ordering::Relaxed) + 1;
    if let Some(d) = other {
        let n = SAME_VA.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            let diff: Vec<usize> = (0..0x38).filter(|&i| d[i] != x[i]).collect();
            crate::xlog_info!("D3D12.X: view at {va:#x}: another resource for the same memory (#{n}); desc bytes that differ {diff:#x?}");
        }
    }
    if misses <= 8 || misses.is_power_of_two() {
        let hits = HITS.load(Ordering::Relaxed);
        let same = SAME_VA.load(Ordering::Relaxed);
        crate::xlog_info!("D3D12.X: views at addresses: {entries} resources, {hits} hits, {misses} misses, {same} for memory that had one");
    }

    let mut r = std::ptr::null_mut();
    // (in COMMON, not the state the title made the memory's buffer in: `depth_uav` keeps that)
    let hr = super::super::super::depth_uav::by_address(|| {
        super::super::super::device_x::create_placed_resource_x(
            this,
            va,
            x.as_ptr(),
            0,
            std::ptr::null(),
            &ID3D12Resource::IID as *const _ as *const GUID,
            &mut r,
        )
    });
    if hr < 0 || r.is_null() {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_warn!("D3D12.X: view at {va:#x}: the resource cannot be made ({hr:#x}); desc {x:02x?}");
        }
        r = std::ptr::null_mut();
    }

    let res_raw = r as usize;
    #[cfg(test)]
    run_test_after_create_before_finish_miss(key, res_raw);

    let outcome = if !release_on {
        let mut made = MADE.lock().unwrap();
        let reg = made.get_or_insert_with(ViewAtRegistry::default);
        reg.finish_miss_untracked(key, this as usize, res_raw)
    } else {
        let (backing, bytes) = if res_raw != 0 {
            classify_backing(this, res_raw)
        } else {
            (BackingKind::Committed, 0)
        };
        let flags_word = u32::from_le_bytes(x[0x30..0x34].try_into().unwrap());
        let is_depth = (flags_word & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32) != 0;
        let initial_pins = (if is_depth { PinFlags::DEPTH_TWIN } else { PinFlags::NONE }).union(pin_on_hit);
        let finish_now = Instant::now();
        let mut made = MADE.lock().unwrap();
        let reg = made.get_or_insert_with(ViewAtRegistry::default);
        reg.finish_miss(
            key,
            this as usize,
            res_raw,
            backing,
            bytes,
            initial_pins,
            finish_now,
            idle,
            take_lease,
        )
    };

    match outcome {
        FinishMiss::Inserted(winner) => ViewAtLease { res: winner, leased: take_lease },
        FinishMiss::Duplicate { winner, duplicate } => {
            // Bind the winner's in-flight lease BEFORE dropping our duplicate so an unwind
            // during duplicate cleanup still releases `winner`'s in-flight count.
            let lease = ViewAtLease { res: winner, leased: take_lease };
            drop(ID3D12Resource::from_raw(duplicate as *mut c_void));
            lease
        }
        FinishMiss::Failed => ViewAtLease::empty(),
    }
}

/// Whether `resource` is a live view-at resource whose SRVs must stay in `vram::TRACKED_SRVS`
/// (including after deferred materialization) while `UCL_VIEW_AT_RELEASE=1` is active.
pub(in crate::hle::d3d12x) fn tracks_resource(resource: usize) -> bool {
    if resource == 0 || !active() {
        return false;
    }
    MADE.lock().unwrap().as_ref().is_some_and(|reg| reg.by_res.contains_key(&resource))
}

/// Atomically apply descriptor-count deltas, optional per-resource pin flags, and an optional
/// `in_flight` lease release in ONE `MADE` lock acquisition (called while `vram::TRACKED_SRVS` is
/// held so descriptor counts stay exact in `TRACKED_SRVS` mutation order).
/// Returns `true` iff `release_lease_res` was non-zero and released under `MADE`.
pub(in crate::hle::d3d12x) fn apply_srv_effects_and_lease(
    deltas: &[(usize, isize)],
    pins: &[(usize, PinFlags)],
    release_lease_res: usize,
) -> bool {
    if !active() || (deltas.is_empty() && pins.is_empty() && release_lease_res == 0) {
        return false;
    }
    if let Some(reg) = MADE.lock().unwrap().as_mut() {
        if !deltas.is_empty() {
            reg.adjust_descs(deltas);
        }
        for &(res, flags) in pins {
            reg.pin(res, flags);
        }
        if release_lease_res != 0 {
            reg.release_in_flight(release_lease_res);
            return true;
        }
    }
    false
}

pub(in crate::hle::d3d12x) fn apply_srv_effects(
    deltas: &[(usize, isize)],
    pins: &[(usize, PinFlags)],
) {
    let _ = apply_srv_effects_and_lease(deltas, pins, 0);
}

/// Apply shared console-heap descriptor count deltas (`console_heap::NAMES`) in `SLOT_WRITES`
/// mutation order (`SLOT_WRITES -> MADE`). No-op when `UCL_VIEW_AT_RELEASE` is inactive.
pub(in crate::hle::d3d12x) fn apply_named_deltas(deltas: &[(usize, isize)]) {
    if deltas.is_empty() || !active() {
        return;
    }
    let now = Instant::now();
    if let Some(reg) = MADE.lock().unwrap().as_mut() {
        reg.adjust_named_descs(deltas, now);
    }
}

pub(in crate::hle::d3d12x) fn pin_resource(res: usize, flags: PinFlags) {
    if res == 0 || !flags.is_pinned() || !active() {
        return;
    }
    if let Some(reg) = MADE.lock().unwrap().as_mut() {
        reg.pin(res, flags);
    }
}

/// Pin `res` and optionally release its `in_flight` lease in ONE `MADE` lock acquisition.
/// Returns `true` iff `release_lease` was requested and applied.
pub(super) fn pin_and_release_lease(res: usize, flags: PinFlags, release_lease: bool) -> bool {
    if res == 0 || !active() || (!flags.is_pinned() && !release_lease) {
        return false;
    }
    if let Some(reg) = MADE.lock().unwrap().as_mut() {
        if flags.is_pinned() {
            reg.pin(res, flags);
        }
        if release_lease {
            reg.release_in_flight(res);
            return true;
        }
    }
    false
}

/// Update backing kind, underlying backing handle, and mapped bytes when a deferred view-at
/// placeholder materializes. Called strictly outside `DEFERRED` and `TRACKED_SRV_WRITES`.
pub(in crate::hle::d3d12x) fn note_materialized(
    res: usize,
    backing_res: usize,
    committed: bool,
    bytes: u64,
) {
    if res == 0 || !active() {
        return;
    }
    if let Some(reg) = MADE.lock().unwrap().as_mut() {
        reg.note_materialized(res, backing_res, committed, bytes);
    }
}

/// Update mapped page bytes for a `Pages`-backed view-at resource (identified either by its own
/// handle or by its materialized deferred `backing_res`). Safe to call under `PAGES` (`PAGES -> MADE`).
pub(in crate::hle::d3d12x) fn note_pages_bytes(res_or_backing: usize, bytes: u64) {
    if res_or_backing == 0 || !active() {
        return;
    }
    if let Some(reg) = MADE.lock().unwrap().as_mut() {
        reg.note_pages_bytes(res_or_backing, bytes);
    }
}

/// Total mapped/resident video-memory bytes currently owned by live view-at textures for `device`
/// (`None` whenever `UCL_VIEW_AT_RELEASE` is inactive, so switch-off leaves `memory_report`
/// unchanged even under `UCL_ACTIVITY=1`). Sub-figure only: never added to `parts` or `counted`.
pub(in crate::hle::d3d12x) fn live_bytes_for(device: usize) -> Option<u64> {
    if !active() {
        return None;
    }
    let bytes = MADE
        .lock()
        .unwrap()
        .as_ref()
        .map_or(0, |reg| reg.live_bytes_for(device));
    Some(bytes)
}

/// Serializes view-at idle sweeps across `MADE` -> `console_heap::is_named` -> `MADE` -> unlocked
/// release. Periodic sweeps (`sweep_now`) use `try_lock()` and skip immediately when busy, while
/// emergency pressure sweeps (`sweep_under_pressure`) block on `lock()` so they wait for any
/// in-flight periodic pass instead of silently returning `(0, 0)`.
/// Lock order: `VIEW_AT_SWEEP_LOCK` is strictly outermost (`VIEW_AT_SWEEP_LOCK` -> `MADE`).
static VIEW_AT_SWEEP_LOCK: Mutex<()> = Mutex::new(());

/// Bounded per-tick incremental budget for idle view-at sweeps: `ceil(idle_len / 4)` clamped to
/// `[1, max_batch]` whenever `idle_len > 0 && max_batch > 0`.
pub(super) fn incremental_view_at_budget(idle_len: usize, max_batch: usize) -> usize {
    if idle_len == 0 || max_batch == 0 {
        return 0;
    }
    idle_len.div_ceil(4).max(1).min(max_batch)
}

#[allow(clippy::too_many_arguments)]
fn sweep_at_inner_detailed(
    now: Instant,
    idle: Duration,
    now_frame: u64,
    min_idle_frames: u64,
    over_budget: bool,
    max_batch: usize,
    incremental: bool,
    blocking: bool,
    deadline: Option<Instant>,
    mut is_named: impl FnMut(usize) -> bool,
    release_fn: impl FnOnce(&[SweptEntry]),
) -> (usize, u64, usize) {
    if !active() || max_batch == 0 {
        return (0, 0, 0);
    }
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return (0, 0, 0);
    }
    let _sweep_guard = if blocking && deadline.is_none() {
        VIEW_AT_SWEEP_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    } else {
        match VIEW_AT_SWEEP_LOCK.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return (0, 0, 0),
        }
    };
    let candidates = {
        let made = MADE.lock().unwrap();
        let Some(reg) = made.as_ref() else { return (0, 0, 0) };
        let limit = if incremental {
            incremental_view_at_budget(reg.idle_queue.len(), max_batch)
        } else {
            max_batch
        };
        if limit == 0 {
            return (0, 0, 0);
        }
        reg.peek_releasable_with_policy(now, idle, now_frame, min_idle_frames, over_budget, limit)
    };
    if candidates.is_empty() {
        return (0, 0, 0);
    }
    let mut ready = Vec::with_capacity(candidates.len());
    let mut still_named = Vec::new();
    for (res, seq) in candidates {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            break;
        }
        if is_named(res) {
            still_named.push((res, seq));
        } else {
            ready.push((res, seq));
        }
    }
    let deferred = still_named.len();
    if ready.is_empty() && still_named.is_empty() {
        return (0, 0, 0);
    }
    let to_release = {
        let mut made = MADE.lock().unwrap();
        let Some(reg) = made.as_mut() else { return (0, 0, 0) };
        reg.commit_releasable_with_policy(
            now,
            idle,
            now_frame,
            min_idle_frames,
            over_budget,
            &ready,
            &still_named,
        )
    };
    let count = to_release.len();
    if count == 0 {
        return (0, 0, deferred);
    }
    let mut swept_bytes: u64 = to_release
        .iter()
        .filter(|e| e.backing != BackingKind::Pages)
        .fold(0u64, |acc, e| acc.saturating_add(e.bytes));
    let pages_keys: Vec<usize> = to_release
        .iter()
        .filter(|e| e.backing == BackingKind::Pages && e.bytes > 0)
        .map(|e| e.pages_target_key)
        .collect();
    if !pages_keys.is_empty() {
        let (excl, uniq_mapped) =
            super::super::super::vram::pages_exclusive_and_unique_bytes(&pages_keys);
        swept_bytes = swept_bytes.saturating_add(excl);
        if let Some(reg) = MADE.lock().unwrap().as_mut() {
            reg.record_swept_pages(excl, uniq_mapped);
        }
    }
    release_fn(&to_release);
    (count, swept_bytes, deferred)
}

#[allow(clippy::too_many_arguments)]
fn sweep_at_inner(
    now: Instant,
    idle: Duration,
    now_frame: u64,
    min_idle_frames: u64,
    over_budget: bool,
    max_batch: usize,
    incremental: bool,
    blocking: bool,
    deadline: Option<Instant>,
    is_named: impl FnMut(usize) -> bool,
    release_fn: impl FnOnce(&[SweptEntry]),
) -> (usize, u64) {
    let (count, bytes, _) = sweep_at_inner_detailed(
        now,
        idle,
        now_frame,
        min_idle_frames,
        over_budget,
        max_batch,
        incremental,
        blocking,
        deadline,
        is_named,
        release_fn,
    );
    (count, bytes)
}

#[allow(clippy::too_many_arguments)]
fn sweep_bounded_chunks_with(
    now_fn: impl Fn() -> Instant,
    idle: Duration,
    now_frame: u64,
    min_idle_frames: u64,
    over_budget: bool,
    max_batch: usize,
    deadline: Instant,
    mut is_named: impl FnMut(usize) -> bool,
    mut release_fn: impl FnMut(&[SweptEntry]),
) -> (usize, u64) {
    let mut total_count = 0usize;
    let mut total_bytes = 0u64;
    let mut remaining = max_batch;
    let mut zero_release_deferred_chunks = 0usize;
    while remaining > 0 && Instant::now() < deadline {
        let chunk = remaining.min(BOUNDED_PRESSURE_SWEEP_CHUNK);
        let (count, bytes, deferred) = sweep_at_inner_detailed(
            now_fn(),
            idle,
            now_frame,
            min_idle_frames,
            over_budget,
            chunk,
            false,
            false,
            Some(deadline),
            &mut is_named,
            &mut release_fn,
        );
        if count == 0 {
            if deferred > 0 && zero_release_deferred_chunks < MAX_DEFERRED_ONLY_CHUNKS {
                zero_release_deferred_chunks += 1;
                continue;
            }
            break;
        }
        zero_release_deferred_chunks = 0;
        total_count = total_count.saturating_add(count);
        total_bytes = total_bytes.saturating_add(bytes);
        remaining = remaining.saturating_sub(count);
    }
    (total_count, total_bytes)
}

/// Release up to `max_batch` eligible idle view-at resources at `now` with cutoff `idle`.
/// Peeks candidates under `MADE`, checks `is_named` strictly outside `MADE`, commits confirmed
/// unnamed candidates under `MADE`, computes exact exclusive vs unique mapped `Pages` bytes before
/// release, and runs `release_fn` strictly outside every lock. Blocks on `VIEW_AT_SWEEP_LOCK` if
/// another sweep is currently active. Returns `(swept_count, swept_bytes)`.
#[cfg(test)]
pub(super) fn sweep_at_with_named_check_limit(
    now: Instant,
    idle: Duration,
    max_batch: usize,
    is_named: impl FnMut(usize) -> bool,
    release_fn: impl FnOnce(&[SweptEntry]),
) -> (usize, u64) {
    sweep_at_with_named_check_limit_frames(now, idle, 0, 0, max_batch, is_named, release_fn)
}

#[cfg(test)]
pub(super) fn sweep_at_with_named_check_limit_frames(
    now: Instant,
    idle: Duration,
    now_frame: u64,
    min_idle_frames: u64,
    max_batch: usize,
    is_named: impl FnMut(usize) -> bool,
    release_fn: impl FnOnce(&[SweptEntry]),
) -> (usize, u64) {
    sweep_at_inner(
        now,
        idle,
        now_frame,
        min_idle_frames,
        false,
        max_batch,
        false,
        true,
        None,
        is_named,
        release_fn,
    )
}

/// Release up to `SWEEP_BATCH_LIMIT` eligible idle view-at resources at `now` with cutoff `idle`.
/// Peeks candidates under `MADE`, checks `is_named` strictly outside `MADE`, commits confirmed
/// unnamed candidates under `MADE`, computes exact exclusive vs unique mapped `Pages` bytes before
/// release, and runs `release_fn` strictly outside every lock. Blocks on `VIEW_AT_SWEEP_LOCK` if
/// another sweep is currently active.
#[cfg(test)]
pub(super) fn sweep_at_with_named_check(
    now: Instant,
    idle: Duration,
    is_named: impl FnMut(usize) -> bool,
    release_fn: impl FnOnce(&[SweptEntry]),
) -> usize {
    sweep_at_with_named_check_limit(now, idle, SWEEP_BATCH_LIMIT, is_named, release_fn).0
}

/// Non-blocking incremental (`ceil(idle_len / 4)`) periodic sweep helper for tests: skips
/// immediately and returns `0` if `VIEW_AT_SWEEP_LOCK` is currently held.
#[cfg(test)]
pub(super) fn sweep_incremental_at_with_named_check(
    now: Instant,
    idle: Duration,
    is_named: impl FnMut(usize) -> bool,
    release_fn: impl FnOnce(&[SweptEntry]),
) -> usize {
    sweep_at_inner(now, idle, 0, 0, false, SWEEP_BATCH_LIMIT, true, false, None, is_named, release_fn).0
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn sweep_at_with(
    now: Instant,
    idle: Duration,
    release_fn: impl FnOnce(&[SweptEntry]),
) -> usize {
    sweep_at_with_named_check(
        now,
        idle,
        super::super::super::console_heap::is_named,
        release_fn,
    )
}

fn release_swept_resources(to_release: &[SweptEntry]) {
    let set_name = name_released();
    for entry in to_release {
        let ptr = entry.res as *mut c_void;
        unsafe {
            if set_name {
                if let Some(r) = ID3D12Resource::from_raw_borrowed(&ptr) {
                    let _ = r.SetName(windows::core::w!("ucl view-at released"));
                }
            }
            // Sole permanent owner (`MADE`) drops its adopted COM handle outside every lock;
            // hooked `res_release` cleans up all UCL tables and hands it to `late_release`.
            drop(ID3D12Resource::from_raw(ptr));
        }
    }
}

#[cfg(test)]
pub(super) fn sweep_at(now: Instant, idle: Duration) -> usize {
    sweep_at_with(now, idle, release_swept_resources)
}

/// Hard-tier pressure sweep called from `vram::reclaim_under_pressure_scoped_with_need` strictly
/// outside every UCL lock. Uses the exact same 2-step `MADE` -> `console_heap::is_named` -> `MADE`
/// -> unlocked `late_release` path as `sweep_now`:
/// - when `deadline` is `None` (OOM / `ReclaimScope::ALL`), blocks on `VIEW_AT_SWEEP_LOCK` and
///   drains up to `max_batch` idle unreferenced resources in one pass;
/// - when `deadline` is `Some(dl)` (bounded `local-only` pass), drains in small non-blocking
///   chunks (`BOUNDED_PRESSURE_SWEEP_CHUNK`) until `max_batch` is reached, no eligible candidates
///   remain, or `Instant::now() >= dl`.
pub(in crate::hle::d3d12x) fn sweep_under_pressure_bounded(
    idle: Duration,
    max_batch: usize,
    over_budget: bool,
    deadline: Option<Instant>,
) -> (usize, u64) {
    if !active() || max_batch == 0 {
        return (0, 0);
    }
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return (0, 0);
    }
    let effective_idle = effective_pressure_sweep_idle(idle_duration(), idle);
    let now_frame = super::super::super::present::presents();
    let Some(dl) = deadline else {
        return sweep_at_inner(
            Instant::now(),
            effective_idle,
            now_frame,
            HARD_MIN_IDLE_FRAMES,
            over_budget,
            max_batch,
            false,
            true,
            None,
            super::super::super::console_heap::is_named,
            release_swept_resources,
        );
    };
    sweep_bounded_chunks_with(
        Instant::now,
        effective_idle,
        now_frame,
        HARD_MIN_IDLE_FRAMES,
        over_budget,
        max_batch,
        dl,
        super::super::super::console_heap::is_named,
        release_swept_resources,
    )
}

pub fn sweep_now() -> usize {
    if !active() {
        return 0;
    }
    let hard = super::super::super::vram::hard_reclaim_active();
    let over_local = super::super::super::vram::local_over_budget_active();
    let pressure = hard || over_local;
    let (idle_len, no_desc_bytes) = {
        let made = MADE.lock().unwrap();
        made.as_ref()
            .map_or((0, 0), |reg| (reg.idle_queue.len(), reg.stats.no_desc_bytes))
    };
    let inc_enabled = super::super::super::console_heap::inc_desc_sweep_enabled();
    let (idle, max_batch, incremental) = effective_periodic_sweep_policy_with_backlog(
        idle_duration(),
        pressure,
        idle_len,
        no_desc_bytes,
        inc_enabled,
    );
    let min_frames = if pressure { HARD_MIN_IDLE_FRAMES } else { PERIODIC_MIN_IDLE_FRAMES };
    let now_frame = super::super::super::present::presents();
    // Under normal periodic sweeps (under budget, small backlog), pace reclamation to
    // ceil(idle_len / 4) when enabled (`UCL_INC_DESC_SWEEP!=0`); under elevated `no descriptor`
    // backlogs or active local/hard pressure, drain in deadline-bounded chunks up to the elevated
    // cap while keeping periodic ticks non-blocking via `VIEW_AT_SWEEP_LOCK.try_lock()`.
    let (count, bytes) = if !incremental && max_batch > SWEEP_BATCH_LIMIT {
        let dl = Instant::now() + PERIODIC_BACKLOG_DEADLINE;
        sweep_bounded_chunks_with(
            Instant::now,
            idle,
            now_frame,
            min_frames,
            pressure,
            max_batch,
            dl,
            super::super::super::console_heap::is_named,
            release_swept_resources,
        )
    } else {
        sweep_at_inner(
            Instant::now(),
            idle,
            now_frame,
            min_frames,
            pressure,
            max_batch,
            incremental,
            false,
            None,
            super::super::super::console_heap::is_named,
            release_swept_resources,
        )
    };
    if count > 0 {
        // Non-blocking fence-retired reap + seal so swept view-at resources (including
        // `CUSTOM(L0)` textures) return VRAM and `live_l0_bytes` promptly without waiting
        // for a budget refusal or OOM.
        unsafe {
            super::super::super::late_release::flush_wait_bounded(
                Duration::ZERO,
                Instant::now() + Duration::from_millis(5),
            );
        }
    }
    if pressure && count > 0 {
        super::super::super::vram::record_hard_reclaim(false, 0, count as u64, bytes, 0, 0);
    }
    count
}

fn host_mem_sample() -> HostMemSample {
    let (host_avail, sys_commit, sys_commit_limit) = unsafe {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut m) != 0 {
            (
                Some(m.ullAvailPhys),
                Some(m.ullTotalPageFile.saturating_sub(m.ullAvailPageFile)),
                Some(m.ullTotalPageFile),
            )
        } else {
            (None, None, None)
        }
    };
    let proc_commit = super::super::super::memory_report::process_commit();
    HostMemSample {
        host_avail,
        proc_commit,
        sys_commit,
        sys_commit_limit,
    }
}

pub fn status_line(local: Option<Segment>) -> Option<String> {
    if !active() {
        return None;
    }
    // Snapshot only live `Pages` target keys with mapped bytes > 0, then drop `MADE` before
    // querying `PAGES` and OS memory APIs.
    let pages_keys: Vec<usize> = {
        let made = MADE.lock().unwrap();
        match made.as_ref() {
            None => {
                if local.is_none() {
                    return None;
                }
                Vec::new()
            }
            Some(reg) => {
                if local.is_none() && reg.by_key.is_empty() && reg.released_count == 0 {
                    return None;
                }
                reg.mapped_pages_targets.values().copied().collect()
            }
        }
    };
    let pages_live = if pages_keys.is_empty() {
        PagesBreakdown::default()
    } else {
        let (exclusive_bytes, unique_mapped_bytes) =
            super::super::super::vram::pages_exclusive_and_unique_bytes(&pages_keys);
        PagesBreakdown {
            exclusive_bytes,
            unique_mapped_bytes,
        }
    };
    let host = host_mem_sample();
    let coherent = super::super::super::title_textures::coherent_download_stats();
    let mut made = MADE.lock().unwrap();
    let reg = made.get_or_insert_with(ViewAtRegistry::default);
    if local.is_none() && reg.by_key.is_empty() && reg.released_count == 0 {
        return None;
    }
    Some(reg.format_status_line(local, host, pages_live, coherent))
}

#[cfg(test)]
thread_local! {
    static TEST_BETWEEN_HIT_AND_TRACK: std::cell::RefCell<Option<Box<dyn FnOnce(usize)>>> =
        const { std::cell::RefCell::new(None) };
    static TEST_BETWEEN_UAV_HIT_AND_CREATE: std::cell::RefCell<Option<Box<dyn FnOnce(usize)>>> =
        const { std::cell::RefCell::new(None) };
    static TEST_AFTER_CREATE_BEFORE_FINISH_MISS: std::cell::RefCell<Option<Box<dyn FnOnce(ViewAtKey, usize)>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn set_test_between_hit_and_track(hook: impl FnOnce(usize) + 'static) {
    TEST_BETWEEN_HIT_AND_TRACK.with(|c| *c.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(test)]
pub(super) fn run_test_between_hit_and_track(res: usize) {
    if let Some(hook) = TEST_BETWEEN_HIT_AND_TRACK.with(|c| c.borrow_mut().take()) {
        hook(res);
    }
}

#[cfg(test)]
pub(super) fn set_test_between_uav_hit_and_create(hook: impl FnOnce(usize) + 'static) {
    TEST_BETWEEN_UAV_HIT_AND_CREATE.with(|c| *c.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(test)]
pub(super) fn run_test_between_uav_hit_and_create(res: usize) {
    if let Some(hook) = TEST_BETWEEN_UAV_HIT_AND_CREATE.with(|c| c.borrow_mut().take()) {
        hook(res);
    }
}

#[cfg(test)]
pub(super) fn set_test_after_create_before_finish_miss(
    hook: impl FnOnce(ViewAtKey, usize) + 'static,
) {
    TEST_AFTER_CREATE_BEFORE_FINISH_MISS.with(|c| *c.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(test)]
fn run_test_after_create_before_finish_miss(key: ViewAtKey, created_res: usize) {
    if let Some(hook) = TEST_AFTER_CREATE_BEFORE_FINISH_MISS.with(|c| c.borrow_mut().take()) {
        hook(key, created_res);
    }
}

/// Thread-local override guard for `UCL_VIEW_AT_RELEASE` / `UCL_VIEW_AT_NAME` /
/// `UCL_VIEW_AT_IDLE_MS` so parallel `--test-threads=8` tests never interfere with each other.
#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestViewAtGuard {
    prev_active: u8,
    prev_name: u8,
    prev_idle: u64,
}

#[cfg(test)]
impl TestViewAtGuard {
    pub(in crate::hle::d3d12x) fn enable(idle_ms: u64, set_name: bool) -> Self {
        let prev_active = TEST_ACTIVE_OVERRIDE.with(|c| c.replace(2));
        let prev_name = TEST_NAME_OVERRIDE.with(|c| c.replace(if set_name { 2 } else { 1 }));
        let prev_idle = TEST_IDLE_MS_OVERRIDE.with(|c| c.replace(idle_ms));
        Self { prev_active, prev_name, prev_idle }
    }
}

#[cfg(test)]
impl Drop for TestViewAtGuard {
    fn drop(&mut self) {
        TEST_ACTIVE_OVERRIDE.with(|c| c.set(self.prev_active));
        TEST_NAME_OVERRIDE.with(|c| c.set(self.prev_name));
        TEST_IDLE_MS_OVERRIDE.with(|c| c.set(self.prev_idle));
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn test_entry_snapshot(
    res: usize,
) -> Option<(usize, usize, PinFlags, BackingKind, u64)> {
    let made = MADE.lock().unwrap();
    let reg = made.as_ref()?;
    let key = reg.by_res.get(&res)?;
    let e = reg.by_key.get(key)?;
    Some((e.live_descs, e.in_flight, e.pinned, e.backing, e.bytes))
}

#[cfg(test)]
pub(super) fn test_entry_last_hit(res: usize) -> Option<Instant> {
    let made = MADE.lock().unwrap();
    let reg = made.as_ref()?;
    let key = reg.by_res.get(&res)?;
    Some(reg.by_key.get(key)?.last_hit)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn test_entry_named_descs(res: usize) -> Option<usize> {
    let made = MADE.lock().unwrap();
    let reg = made.as_ref()?;
    let key = reg.by_res.get(&res)?;
    Some(reg.by_key.get(key)?.named_descs)
}

#[cfg(test)]
pub(super) fn test_sweep_skipped_still_named() -> u64 {
    MADE.lock()
        .unwrap()
        .as_ref()
        .map_or(0, |reg| reg.sweep_skipped_still_named)
}

#[cfg(test)]
pub(super) fn test_clear_pins_for_test(res: usize) {
    if let Some(reg) = MADE.lock().unwrap().as_mut() {
        if let Some(key) = reg.by_res.get(&res).copied() {
            if let Some(entry) = reg.by_key.get_mut(&key) {
                ViewAtRegistry::detach_idle(&mut reg.idle_queue, entry);
                reg.stats.unaccount(entry);
                entry.pinned = PinFlags::NONE;
                reg.stats.account(entry);
                ViewAtRegistry::attach_idle_if_candidate(&mut reg.idle_queue, entry);
            }
        }
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn test_insert_synthetic(res: usize, live_descs: usize) {
    let mut made = MADE.lock().unwrap();
    let reg = made.get_or_insert_with(ViewAtRegistry::default);
    let mut desc = [0u8; 0x38];
    desc[0] = 3;
    desc[0x10..0x18].copy_from_slice(&(res as u64).to_le_bytes());
    let key = (res as u64, desc);
    let now = Instant::now();
    let _ = reg.finish_miss(
        key,
        1,
        res,
        BackingKind::Committed,
        64 << 10,
        PinFlags::NONE,
        now,
        Duration::from_secs(5),
        false,
    );
    if live_descs > 0 {
        reg.adjust_descs(&[(res, live_descs as isize)]);
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn test_remove_synthetic(res: usize) {
    if let Some(reg) = MADE.lock().unwrap().as_mut() {
        if let Some(key) = reg.by_res.remove(&res) {
            if let Some(mut entry) = reg.by_key.remove(&key) {
                ViewAtRegistry::detach_idle(&mut reg.idle_queue, &mut entry);
                if entry.backing_res != 0 {
                    reg.by_backing_res.remove(&entry.backing_res);
                }
                reg.mapped_pages_targets.remove(&entry.res);
                reg.stats.unaccount(&entry);
            }
        }
    }
}

#[cfg(test)]
pub(super) fn test_registry_counts() -> (usize, u64, u64) {
    let made = MADE.lock().unwrap();
    made.as_ref().map_or((0, 0, 0), |reg| {
        (reg.by_key.len(), reg.released_count, reg.made_again_after_release)
    })
}

#[cfg(test)]
pub(super) fn test_released_pages_bytes() -> (u64, u64) {
    let made = MADE.lock().unwrap();
    made.as_ref().map_or((0, 0), |reg| {
        (reg.released_pages_excl_bytes, reg.released_pages_mapped_bytes)
    })
}

#[cfg(test)]
pub(super) fn test_assert_registry_invariants() {
    if let Some(reg) = MADE.lock().unwrap().as_ref() {
        reg.assert_invariants();
    }
}

#[cfg(test)]
pub(super) fn test_reset_registry() {
    let mut made = MADE.lock().unwrap();
    *made = None;
}

#[cfg(test)]
mod pressure_thrash_protection_tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;

    #[test]
    fn pressure_sweep_idle_enforces_1000ms_floor_unless_base_is_shorter() {
        let default_base = Duration::from_millis(DEFAULT_IDLE_MS);
        // Short 250 ms caller (`vram::HARD_IDLE`) is raised to PERIODIC_HARD_IDLE_MS (1000 ms).
        assert_eq!(
            effective_pressure_sweep_idle(default_base, Duration::from_millis(250)),
            Duration::from_millis(PERIODIC_HARD_IDLE_MS)
        );
        // Longer requested idle stays capped at base_idle.
        assert_eq!(
            effective_pressure_sweep_idle(default_base, Duration::from_millis(2000)),
            Duration::from_millis(2000)
        );
        assert_eq!(
            effective_pressure_sweep_idle(default_base, Duration::from_millis(10_000)),
            default_base
        );
        // Explicit shorter UCL_VIEW_AT_IDLE_MS override is still honored.
        let explicit_short = Duration::from_millis(300);
        assert_eq!(
            effective_pressure_sweep_idle(explicit_short, Duration::from_millis(250)),
            explicit_short
        );
        assert!(PERIODIC_HARD_IDLE_MS >= 1500);
        assert!(PERIODIC_CONSERVATIVE_IDLE_MS >= 2000);
        assert!(DEFAULT_IDLE_MS >= PERIODIC_CONSERVATIVE_IDLE_MS);
        assert!(HARD_MIN_IDLE_FRAMES >= 16);
        assert!(PERIODIC_MIN_IDLE_FRAMES >= 24);
        assert_eq!(OVER_BUDGET_MIN_IDLE_FRAMES, 2);
        assert_eq!(OVER_BUDGET_TIME_AWARE_IDLE_MS, 1500);
    }

    #[test]
    fn time_aware_over_budget_policy_prevents_low_fps_starvation_and_thrash() {
        let mut reg = ViewAtRegistry::default();
        let t0 = Instant::now();
        let pressure_idle = effective_pressure_sweep_idle(
            Duration::from_millis(DEFAULT_IDLE_MS),
            Duration::from_millis(PERIODIC_HARD_IDLE_MS),
        );
        assert_eq!(pressure_idle, Duration::from_millis(1500));

        let mut desc = [0u8; 0x38];
        desc[0] = 3;
        let key_idle = (0x9300_0000u64, view_at_key(desc));
        let res_idle = 0x93001usize;
        assert_eq!(
            reg.finish_miss(
                key_idle,
                1,
                res_idle,
                BackingKind::Committed,
                4 << 20,
                PinFlags::NONE,
                t0,
                pressure_idle,
                false,
            ),
            FinishMiss::Inserted(res_idle)
        );
        reg.by_key.get_mut(&key_idle).unwrap().last_hit_frame = 100;

        // 1. At 1 FPS (dt = 1000 ms/frame) under local > budget (over_budget = true):
        //    - 0 frames / 0 ms: NOT eligible
        //    - 1 frame / 1000 ms: NOT eligible (< 2 frames and < 1500 ms)
        //    - 2 frames / 2000 ms: IS eligible (no 16-32 s starvation!)
        let e = &reg.by_key[&key_idle];
        assert!(!ViewAtRegistry::releasable_with_policy(
            e,
            t0,
            pressure_idle,
            100,
            HARD_MIN_IDLE_FRAMES,
            true,
        ));
        assert!(!ViewAtRegistry::releasable_with_policy(
            e,
            t0 + Duration::from_millis(1000),
            pressure_idle,
            101,
            HARD_MIN_IDLE_FRAMES,
            true,
        ));
        assert!(
            ViewAtRegistry::releasable_with_policy(
                e,
                t0 + Duration::from_millis(2000),
                pressure_idle,
                102,
                HARD_MIN_IDLE_FRAMES,
                true,
            ),
            "at 1 FPS under local > budget, 2 idle frames (2000 ms) must be eligible for release"
        );

        // 2. Never evict a texture used within < 2 frames (even at 0.5 FPS = 2000 ms/frame)
        //    OR < 1000 ms / < 1500 ms (even at 30-60 FPS with many frames elapsed).
        assert!(
            !ViewAtRegistry::releasable_with_policy(
                e,
                t0 + Duration::from_millis(2000),
                pressure_idle,
                101,
                HARD_MIN_IDLE_FRAMES,
                true,
            ),
            "used 1 frame ago (< 2 frames) must NEVER be evicted even at 0.5 FPS"
        );
        assert!(
            !ViewAtRegistry::releasable_with_policy(
                e,
                t0 + Duration::from_millis(999),
                pressure_idle,
                160,
                HARD_MIN_IDLE_FRAMES,
                true,
            ),
            "used < 1000 ms ago must NEVER be evicted even at 60 FPS"
        );
        assert!(
            !ViewAtRegistry::releasable_with_policy(
                e,
                t0 + Duration::from_millis(1499),
                pressure_idle,
                145,
                HARD_MIN_IDLE_FRAMES,
                true,
            ),
            "used < 1500 ms ago must stay protected at 30+ FPS"
        );
        // Even with a short explicit idle (e.g. 250 ms), 2 frames at 999 ms stays protected.
        assert!(
            !ViewAtRegistry::releasable_with_policy(
                e,
                t0 + Duration::from_millis(999),
                Duration::from_millis(250),
                102,
                HARD_MIN_IDLE_FRAMES,
                true,
            ),
            "time-aware over-budget floor must still require >= 1500 ms when < 16 frames"
        );
        // At 30+ FPS after 1500 ms (45 frames), eligible.
        assert!(ViewAtRegistry::releasable_with_policy(
            e,
            t0 + Duration::from_millis(1500),
            pressure_idle,
            145,
            HARD_MIN_IDLE_FRAMES,
            true,
        ));

        // 3. Under budget (over_budget = false): conservative floors hold (24 frames periodic /
        //    16 frames non-over-budget hard).
        let periodic_idle = Duration::from_millis(DEFAULT_IDLE_MS);
        assert!(periodic_idle >= Duration::from_millis(PERIODIC_CONSERVATIVE_IDLE_MS));
        assert!(!ViewAtRegistry::releasable_with_policy(
            e,
            t0 + Duration::from_millis(2000),
            pressure_idle,
            102,
            HARD_MIN_IDLE_FRAMES,
            false,
        ));
        assert!(!ViewAtRegistry::releasable_with_policy(
            e,
            t0 + Duration::from_secs(15),
            pressure_idle,
            115,
            HARD_MIN_IDLE_FRAMES,
            false,
        ));
        assert!(ViewAtRegistry::releasable_with_policy(
            e,
            t0 + Duration::from_secs(16),
            pressure_idle,
            116,
            HARD_MIN_IDLE_FRAMES,
            false,
        ));
        assert!(!ViewAtRegistry::releasable_with_policy(
            e,
            t0 + Duration::from_secs(23),
            periodic_idle,
            123,
            PERIODIC_MIN_IDLE_FRAMES,
            false,
        ));
        assert!(ViewAtRegistry::releasable_with_policy(
            e,
            t0 + Duration::from_secs(24),
            periodic_idle,
            124,
            PERIODIC_MIN_IDLE_FRAMES,
            false,
        ));

        // 4. Pinned and named textures remain protected even under over_budget = true.
        let mut pinned_entry = e.clone();
        pinned_entry.pinned = PinFlags::UAV;
        assert!(!ViewAtRegistry::releasable_with_policy(
            &pinned_entry,
            t0 + Duration::from_secs(10),
            pressure_idle,
            102,
            HARD_MIN_IDLE_FRAMES,
            true,
        ));
        let mut named_entry = e.clone();
        named_entry.named_descs = 1;
        assert!(!ViewAtRegistry::releasable_with_policy(
            &named_entry,
            t0 + Duration::from_secs(10),
            pressure_idle,
            102,
            HARD_MIN_IDLE_FRAMES,
            true,
        ));

        // 5. End-to-end peek + commit on ViewAtRegistry at 1 FPS under local > budget.
        let t_2f = t0 + Duration::from_millis(2000);
        assert!(reg
            .peek_releasable_with_policy(t_2f, pressure_idle, 102, HARD_MIN_IDLE_FRAMES, false, 16)
            .is_empty());
        let ready = reg.peek_releasable_with_policy(t_2f, pressure_idle, 102, HARD_MIN_IDLE_FRAMES, true, 16);
        assert_eq!(ready.len(), 1);
        let swept = reg.commit_releasable_with_policy(
            t_2f,
            pressure_idle,
            102,
            HARD_MIN_IDLE_FRAMES,
            true,
            &ready,
            &[],
        );
        assert_eq!(swept.len(), 1);
        assert_eq!(swept[0].res, res_idle);
        reg.assert_invariants();

        // 6. Bounded deadline: an already-expired deadline returns (0, 0) immediately.
        assert_eq!(
            sweep_under_pressure_bounded(
                pressure_idle,
                HARD_PRESSURE_SWEEP_BATCH_LIMIT,
                true,
                Some(Instant::now()),
            ),
            (0, 0)
        );
    }

    #[test]
    fn proactive_backlog_policy_lifts_small_choke_and_scales_under_pressure() {
        let base = Duration::from_millis(DEFAULT_IDLE_MS);
        // Steady state: under budget, small backlog -> conservative 128 cap + incremental on.
        assert_eq!(
            effective_periodic_sweep_policy_with_backlog(base, false, 100, 16 << 20, true),
            (base, SWEEP_BATCH_LIMIT, true)
        );
        // Under budget with large count backlog -> keeps conservative 5000 ms idle, lifts batch to 512, disables /4 choke.
        assert_eq!(
            effective_periodic_sweep_policy_with_backlog(
                base,
                false,
                PROACTIVE_BACKLOG_COUNT,
                16 << 20,
                true,
            ),
            (base, PERIODIC_HARD_SWEEP_BATCH_LIMIT, false)
        );
        // Under budget with large byte backlog -> keeps conservative 5000 ms idle, lifts batch to 512, disables /4 choke.
        assert_eq!(
            effective_periodic_sweep_policy_with_backlog(
                base,
                false,
                64,
                PROACTIVE_BACKLOG_BYTES,
                true,
            ),
            (base, PERIODIC_HARD_SWEEP_BATCH_LIMIT, false)
        );
        // Active pressure with moderate backlog -> 1500 ms idle, 512 cap, incremental off.
        assert_eq!(
            effective_periodic_sweep_policy_with_backlog(base, true, 200, 100 << 20, true),
            (
                Duration::from_millis(PERIODIC_HARD_IDLE_MS),
                PERIODIC_HARD_SWEEP_BATCH_LIMIT,
                false,
            )
        );
        // Active pressure with deep backlog (> 512) -> scales to HARD_PRESSURE_SWEEP_BATCH_LIMIT (1024).
        assert_eq!(
            effective_periodic_sweep_policy_with_backlog(base, true, 10_046, 585 << 20, true),
            (
                Duration::from_millis(PERIODIC_HARD_IDLE_MS),
                HARD_PRESSURE_SWEEP_BATCH_LIMIT,
                false,
            )
        );
    }

    #[test]
    fn over_budget_peek_prioritizes_materialized_bytes_while_protecting_bound_and_pinned() {
        let mut reg = ViewAtRegistry::default();
        let t0 = Instant::now();
        let idle = Duration::from_millis(PERIODIC_HARD_IDLE_MS);

        let make_key = |va: u64, tag: u8| {
            let mut d = [0u8; 0x38];
            d[0] = 3;
            d[0x10] = tag;
            (va, view_at_key(d))
        };

        // 10 older 0-byte unmaterialized placeholders at t0.
        for i in 0..10usize {
            let k = make_key(0xA100_0000 + (i as u64) * 0x1000, i as u8);
            let res = 0xA1000 + i;
            assert_eq!(
                reg.finish_miss(k, 1, res, BackingKind::Pages, 0, PinFlags::NONE, t0, idle, false),
                FinishMiss::Inserted(res)
            );
            reg.by_key.get_mut(&k).unwrap().last_hit_frame = 10;
        }
        // 4 slightly newer materialized (4 MiB) textures at t0 + 100 ms (all eligible at t0 + 2s).
        for i in 0..4usize {
            let k = make_key(0xA200_0000 + (i as u64) * 0x1000, i as u8);
            let res = 0xA2000 + i;
            assert_eq!(
                reg.finish_miss(
                    k,
                    1,
                    res,
                    BackingKind::Committed,
                    4 << 20,
                    PinFlags::NONE,
                    t0 + Duration::from_millis(100 + i as u64),
                    idle,
                    false,
                ),
                FinishMiss::Inserted(res)
            );
            reg.by_key.get_mut(&k).unwrap().last_hit_frame = 10;
        }
        // Protected materialized entries: pinned UAV, bound live_descs, named_descs, in_flight, and fresh (< 2 frames).
        let k_pin = make_key(0xA300_0000, 1);
        reg.finish_miss(k_pin, 1, 0xA3001, BackingKind::Committed, 8 << 20, PinFlags::UAV, t0, idle, false);
        let k_live = make_key(0xA300_1000, 2);
        reg.finish_miss(k_live, 1, 0xA3002, BackingKind::Committed, 8 << 20, PinFlags::NONE, t0, idle, false);
        reg.adjust_descs(&[(0xA3002, 1)]);
        let k_named = make_key(0xA300_2000, 3);
        reg.finish_miss(k_named, 1, 0xA3003, BackingKind::Committed, 8 << 20, PinFlags::NONE, t0, idle, false);
        reg.adjust_named_descs(&[(0xA3003, 1)], t0);
        let k_flight = make_key(0xA300_3000, 4);
        reg.finish_miss(k_flight, 1, 0xA3004, BackingKind::Committed, 8 << 20, PinFlags::NONE, t0, idle, true);
        let k_fresh = make_key(0xA300_4000, 5);
        reg.finish_miss(k_fresh, 1, 0xA3005, BackingKind::Committed, 8 << 20, PinFlags::NONE, t0, idle, false);
        reg.by_key.get_mut(&k_fresh).unwrap().last_hit_frame = 11; // only 1 frame old at frame 12

        let now = t0 + Duration::from_secs(2);
        // Under-budget (`over_budget = false`) at frame 40 keeps pure oldest-first (placeholders first).
        let under = reg.peek_releasable_with_policy(now, idle, 40, HARD_MIN_IDLE_FRAMES, false, 4);
        assert_eq!(
            under.iter().map(|&(r, _)| r).collect::<Vec<_>>(),
            vec![0xA1000, 0xA1001, 0xA1002, 0xA1003],
        );

        // Over-budget (`over_budget = true`) at frame 12 (2 frames idle, 2000 ms): selects the 4
        // materialized textures first (oldest-first) and pads remaining 2 slots with oldest
        // placeholders, while strictly skipping pinned/live/named/in-flight/fresh (< 2 frames).
        let over = reg.peek_releasable_with_policy(now, idle, 12, HARD_MIN_IDLE_FRAMES, true, 6);
        assert_eq!(
            over.iter().map(|&(r, _)| r).collect::<Vec<_>>(),
            vec![0xA2000, 0xA2001, 0xA2002, 0xA2003, 0xA1000, 0xA1001],
        );
        for protected in [0xA3001usize, 0xA3002, 0xA3003, 0xA3004, 0xA3005] {
            assert!(
                !over.iter().any(|&(r, _)| r == protected),
                "protected entry {protected:#x} must never be selected under pressure"
            );
        }
        reg.assert_invariants();
    }

    #[test]
    fn bounded_chunks_continue_past_still_named_cluster() {
        struct Cleanup(Vec<usize>);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                for &r in &self.0 {
                    test_remove_synthetic(r);
                }
                crate::hle::d3d12x::vram::set_srv_tracking_for_test(false);
            }
        }

        let _vram_lock = crate::hle::d3d12x::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _va_guard = TestViewAtGuard::enable(1500, false);
        crate::hle::d3d12x::vram::set_srv_tracking_for_test(true);
        test_reset_registry();

        // Insert a full chunk of older `still_named` entries followed by 6 unnamed releasable entries.
        let mut all_ids = Vec::new();
        let named_base = 0x7910_0000usize;
        let free_base = 0x7920_0000usize;
        let t0 = Instant::now();
        {
            let mut made = MADE.lock().unwrap();
            let reg = made.get_or_insert_with(ViewAtRegistry::default);
            for i in 0..BOUNDED_PRESSURE_SWEEP_CHUNK {
                let res = named_base + i;
                all_ids.push(res);
                let mut d = [0u8; 0x38];
                d[0] = 3;
                d[0x10..0x18].copy_from_slice(&(res as u64).to_le_bytes());
                let _ = reg.finish_miss(
                    (res as u64, d),
                    1,
                    res,
                    BackingKind::Committed,
                    64 << 10,
                    PinFlags::NONE,
                    t0,
                    Duration::from_millis(1500),
                    false,
                );
            }
            for i in 0..6usize {
                let res = free_base + i;
                all_ids.push(res);
                let mut d = [0u8; 0x38];
                d[0] = 3;
                d[0x10..0x18].copy_from_slice(&(res as u64).to_le_bytes());
                let _ = reg.finish_miss(
                    (res as u64, d),
                    1,
                    res,
                    BackingKind::Committed,
                    1 << 20,
                    PinFlags::NONE,
                    t0 + Duration::from_millis(10 + i as u64),
                    Duration::from_millis(1500),
                    false,
                );
            }
        }
        let _cleanup = Cleanup(all_ids);

        let now = t0 + Duration::from_secs(60);
        let dl = Instant::now() + Duration::from_secs(2);
        let mut released = Vec::new();
        let (count, bytes) = sweep_bounded_chunks_with(
            || now,
            Duration::from_millis(1500),
            0,
            0,
            true,
            BOUNDED_PRESSURE_SWEEP_CHUNK * 2,
            dl,
            |res| res >= named_base && res < named_base + BOUNDED_PRESSURE_SWEEP_CHUNK,
            |entries| released.extend(entries.iter().map(|e| e.res)),
        );
        assert_eq!(count, 6, "bounded sweep must continue past a deferred still_named chunk");
        assert_eq!(bytes, 6 << 20);
        assert_eq!(
            released,
            (0..6).map(|i| free_base + i).collect::<Vec<_>>(),
            "only unnamed entries may be released; still_named entries stay deferred"
        );
        test_assert_registry_invariants();
    }
}

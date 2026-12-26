//! The table of the title's placed textures: an entry per texture, found by its address.
use super::*;

pub(super) struct Entry {
    pub(super) device: usize,
    /// PC allocation size of a committed resource (zero for placed resources and test entries)
    pub(super) committed_bytes: u64,
    /// Why this entry used a committed resource (`CommittedReason::None` when placed/small_tex)
    pub(super) committed_reason: CommittedReason,
    /// the title's address of the texture
    pub(super) va: usize,
    /// where its bytes are read and its CPU writes watched: `va`, or – for a texture in a GPU
    /// view of the title's CPU memory with nothing mapped there – the same offset in the CPU
    /// view (`kernelx::mirrors`)
    pub(super) src: usize,
    /// `va` lies in a GPU view: `src` is checked again when that view's mappings change
    pub(super) in_gpu_view: bool,
    /// Whether `src` was classified inside a UMA view window when linked into `Table`
    /// (`view_coarse` vs `coarse`), so unlinking always decrements the exact same map even if
    /// view-window classification changes later.
    pub(super) in_view: bool,
    /// the title mapped pages of a GPU view under it (the queue's page mappings): `src` is `va`,
    /// and each upload reads its pages where they are kept (`texture_upload::PageMap`)
    pub(super) paged: bool,
    pub(super) tex: Arc<xg::Texture>,
    /// the state the title's submitted work leaves the texture in (uploads leave it there):
    /// the creation state, then what its transitions give – one state for every subresource,
    /// or one per subresource (D3D12 order) while they differ
    pub(super) states: Vec<D3D12_RESOURCE_STATES>,
    /// not uploaded yet (made since the last submit)
    pub(super) pending: bool,
    /// the title's GPU work wrote it (CopyTextureRegion into it): its CPU view is stale from
    /// then on and no longer uploaded
    pub(super) gpu_written: bool,
    /// the calls of the queue's page mappings made when a list that writes it was last submitted
    /// (`kernelx::mirrors::calls`): a mapping changed under it by a later call is newer than the
    /// GPU's write
    pub(super) written_call: u64,
    /// Last submitted GPU writer: one for the whole resource while uniform, otherwise one per
    /// subresource in D3D12 order. Empty until a tracked write is submitted.
    pub(super) gpu_writers: Vec<Option<GpuWriter>>,
    /// CPU memory is the source of this texture and must be watched/uploaded. False for a
    /// GPU-owned UAV/render target retained only for future coherency readback.
    pub(super) cpu_backed: bool,
    /// backed by shared `vram::Pages` tiles (overlapping placements share video memory)
    pub(super) placed: bool,
    /// tiles were unmapped after a different-range placement superseded this texture
    pub(super) unmapped: bool,
    /// monotonic registration generation (newest wins when uncovering shadowed textures)
    pub(super) generation: u64,
    /// what its pages held at its last upload
    pub(super) known: texture_upload::Known,
    /// the GPU can write it other than by copies (a render target, a UAV): UCL does not see all of
    /// that, so when the CPU's bytes of it change it goes up as a whole
    pub(super) target: bool,
    /// True once `dead_textures` ended this shadowed entry (or pruned it as non-endable), so
    /// `covered_for_dead_textures(None, ..)` skips it on subsequent 250 ms ticks (Req (c)).
    pub(super) dead_ended: bool,
    /// Monotonically incremented whenever this entry is revived (materialized) or uncovered from
    /// `shadowed`, guarding `prune_dead_candidates` and `note_dead_ended_if_revival` against
    /// stale snapshots taken before the revival (Claude #4168-3 / #4170 B).
    pub(super) revival_gen: u64,
    /// True only when `requeue_materialized` revived this entry while shadowed (restricting
    /// `requeue_generations` retries strictly to genuinely revived shadowed entries).
    pub(super) revived_while_shadowed: bool,
    /// Diagnostic-only: true once this entry has been written by a CPU upload or GPU write.
    pub(super) ever_written: bool,
    /// Monotonic activation order (bumped on insert and on `view_at` revive) so uncover picks the
    /// most recently activated overlapping texture without altering `generation`.
    pub(super) active_order: u64,
    /// True once this entry has ever entered `Table::shadowed` (log-only gauge, `rev#4230`).
    pub(super) ever_covered: bool,
    /// Lock-free tracker attached while active after a `view_at` revive (`rev#4230`).
    pub(super) revive_track: Option<Arc<ReviveTrack>>,
}

/// Lock-free per-entry tracker for revived active entries (`rev#4230` Items 1-2).
pub(super) struct ReviveTrack {
    pub(super) last_hit_ms: std::sync::atomic::AtomicU64,
    pub(super) hit_seq: std::sync::atomic::AtomicU64,
    pub(super) upload_hit_seq: std::sync::atomic::AtomicU64,
    pub(super) uploads_since_hit: std::sync::atomic::AtomicU64,
}

impl ReviveTrack {
    fn new(now_ms: u64) -> Self {
        Self {
            last_hit_ms: std::sync::atomic::AtomicU64::new(now_ms),
            hit_seq: std::sync::atomic::AtomicU64::new(1),
            upload_hit_seq: std::sync::atomic::AtomicU64::new(0),
            uploads_since_hit: std::sync::atomic::AtomicU64::new(0),
        }
    }

    pub(super) fn note_hit(&self, now_ms: u64) {
        self.last_hit_ms.store(now_ms, Ordering::Release);
        self.hit_seq.fetch_add(1, Ordering::Release);
    }

    pub(super) fn note_refresh_upload(&self) {
        let seq = self.hit_seq.load(Ordering::Acquire);
        if self.upload_hit_seq.swap(seq, Ordering::AcqRel) != seq {
            self.uploads_since_hit.store(1, Ordering::Release);
        } else {
            self.uploads_since_hit.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn uploads_since_last_hit(&self) -> u64 {
        let seq = self.hit_seq.load(Ordering::Acquire);
        if self.upload_hit_seq.load(Ordering::Acquire) == seq {
            self.uploads_since_hit.load(Ordering::Relaxed)
        } else {
            0
        }
    }
}

pub(super) fn revive_now_ms() -> u64 {
    static ORIGIN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let origin = ORIGIN.get_or_init(std::time::Instant::now);
    (std::time::Instant::now().saturating_duration_since(*origin).as_millis() as u64).saturating_add(1)
}

static REVIVED_BLOOM: [std::sync::atomic::AtomicU32; SHADOWED_BLOOM_LEN] =
    [const { std::sync::atomic::AtomicU32::new(0) }; SHADOWED_BLOOM_LEN];
static REVIVED_TRACKS: std::sync::RwLock<Option<std::collections::HashMap<usize, Arc<ReviveTrack>>>> =
    std::sync::RwLock::new(None);

#[inline]
pub(super) fn maybe_revived_fast(res: usize) -> bool {
    res != 0 && REVIVED_BLOOM[shadowed_bloom_idx(res)].load(Ordering::Acquire) != 0
}

pub(super) fn register_revive_track(res: usize, now_ms: u64) -> Arc<ReviveTrack> {
    let track = Arc::new(ReviveTrack::new(now_ms));
    let mut g = REVIVED_TRACKS.write().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(std::collections::HashMap::new);
    if map.insert(res, Arc::clone(&track)).is_none() {
        REVIVED_BLOOM[shadowed_bloom_idx(res)].fetch_add(1, Ordering::Release);
    }
    track
}

pub(super) fn unregister_revive_track(res: usize) {
    if res == 0 || !maybe_revived_fast(res) {
        return;
    }
    let mut g = REVIVED_TRACKS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = g.as_mut() {
        if map.remove(&res).is_some() {
            let slot = &REVIVED_BLOOM[shadowed_bloom_idx(res)];
            let _ = slot.try_update(Ordering::Release, Ordering::Relaxed, |v| Some(v.saturating_sub(1)));
        }
    }
}

pub(super) fn note_revived_view_at_hit(res: usize) {
    if !maybe_revived_fast(res) {
        return;
    }
    let now_ms = revive_now_ms();
    let g = REVIVED_TRACKS.read().unwrap_or_else(|e| e.into_inner());
    if let Some(track) = g.as_ref().and_then(|m| m.get(&res)) {
        track.note_hit(now_ms);
    }
}

pub(super) fn note_revived_refresh_upload(res: usize) {
    if !maybe_revived_fast(res) {
        return;
    }
    let g = REVIVED_TRACKS.read().unwrap_or_else(|e| e.into_inner());
    if let Some(track) = g.as_ref().and_then(|m| m.get(&res)) {
        track.note_refresh_upload();
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct GaugeBucket {
    pub(in crate::hle::d3d12x) count: u64,
    pub(in crate::hle::d3d12x) bytes: u64,
}

impl GaugeBucket {
    #[inline]
    fn add(&mut self, bytes: u64) {
        self.count += 1;
        self.bytes += bytes;
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct OldReviveUploads {
    pub(in crate::hle::d3d12x) up0: GaugeBucket,
    pub(in crate::hle::d3d12x) up1: GaugeBucket,
    pub(in crate::hle::d3d12x) up2p: GaugeBucket,
    pub(in crate::hle::d3d12x) tot_up: u64,
}

impl OldReviveUploads {
    #[inline]
    fn add(&mut self, bytes: u64, ups: u64) {
        match ups {
            0 => self.up0.add(bytes),
            1 => self.up1.add(bytes),
            _ => self.up2p.add(bytes),
        }
        self.tot_up += ups;
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct ReviveGauge {
    pub(in crate::hle::d3d12x) total: GaugeBucket,
    /// `[0]` `< 20 s`, `[1]` `20..=120 s`, `[2]` `> 120 s`.
    pub(in crate::hle::d3d12x) ages: [GaugeBucket; 3],
}

impl ReviveGauge {
    #[inline]
    fn add(&mut self, bytes: u64, age_ms: u64) -> usize {
        self.total.add(bytes);
        let idx = if age_ms < 20_000 {
            0
        } else if age_ms <= 120_000 {
            1
        } else {
            2
        };
        self.ages[idx].add(bytes);
        idx
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct SmallCommittedGauge {
    pub(in crate::hle::d3d12x) total: GaugeBucket,
    pub(in crate::hle::d3d12x) never_cov: GaugeBucket,
    pub(in crate::hle::d3d12x) uncov: GaugeBucket,
    pub(in crate::hle::d3d12x) rev_alone: ReviveGauge,
    pub(in crate::hle::d3d12x) rev_large_tgt: ReviveGauge,
    pub(in crate::hle::d3d12x) rev_large_tgt_old_up: OldReviveUploads,
    pub(in crate::hle::d3d12x) rev_same_rng: ReviveGauge,
    pub(in crate::hle::d3d12x) rev_same_rng_old_up: OldReviveUploads,
    pub(in crate::hle::d3d12x) cov_held: GaugeBucket,
    pub(in crate::hle::d3d12x) other: GaugeBucket,
}

impl SmallCommittedGauge {
    pub(in crate::hle::d3d12x) fn format_line(&self) -> String {
        let mb = |b: u64| b >> 20;
        let other_part = if self.other.count > 0 {
            format!("; other={}/{}M", self.other.count, mb(self.other.bytes))
        } else {
            String::new()
        };
        format!(
            "small->committed materialized gauge (total {}/{}M): never_cov={}/{}M; uncov={}/{}M; rev_alone={}/{}M(<20s={}/{}M 20-120s={}/{}M >120s={}/{}M); rev_large_tgt={}/{}M(<20s={}/{}M 20-120s={}/{}M >120s={}/{}M [>120s_up: 0={}/{}M 1={}/{}M 2+={}/{}M tot_up={}]); rev_same_rng={}/{}M(<20s={}/{}M 20-120s={}/{}M >120s={}/{}M [>120s_up: 0={}/{}M 1={}/{}M 2+={}/{}M tot_up={}]); cov_held={}/{}M{other_part}",
            self.total.count, mb(self.total.bytes),
            self.never_cov.count, mb(self.never_cov.bytes),
            self.uncov.count, mb(self.uncov.bytes),
            self.rev_alone.total.count, mb(self.rev_alone.total.bytes),
            self.rev_alone.ages[0].count, mb(self.rev_alone.ages[0].bytes),
            self.rev_alone.ages[1].count, mb(self.rev_alone.ages[1].bytes),
            self.rev_alone.ages[2].count, mb(self.rev_alone.ages[2].bytes),
            self.rev_large_tgt.total.count, mb(self.rev_large_tgt.total.bytes),
            self.rev_large_tgt.ages[0].count, mb(self.rev_large_tgt.ages[0].bytes),
            self.rev_large_tgt.ages[1].count, mb(self.rev_large_tgt.ages[1].bytes),
            self.rev_large_tgt.ages[2].count, mb(self.rev_large_tgt.ages[2].bytes),
            self.rev_large_tgt_old_up.up0.count, mb(self.rev_large_tgt_old_up.up0.bytes),
            self.rev_large_tgt_old_up.up1.count, mb(self.rev_large_tgt_old_up.up1.bytes),
            self.rev_large_tgt_old_up.up2p.count, mb(self.rev_large_tgt_old_up.up2p.bytes),
            self.rev_large_tgt_old_up.tot_up,
            self.rev_same_rng.total.count, mb(self.rev_same_rng.total.bytes),
            self.rev_same_rng.ages[0].count, mb(self.rev_same_rng.ages[0].bytes),
            self.rev_same_rng.ages[1].count, mb(self.rev_same_rng.ages[1].bytes),
            self.rev_same_rng.ages[2].count, mb(self.rev_same_rng.ages[2].bytes),
            self.rev_same_rng_old_up.up0.count, mb(self.rev_same_rng_old_up.up0.bytes),
            self.rev_same_rng_old_up.up1.count, mb(self.rev_same_rng_old_up.up1.bytes),
            self.rev_same_rng_old_up.up2p.count, mb(self.rev_same_rng_old_up.up2p.bytes),
            self.rev_same_rng_old_up.tot_up,
            self.cov_held.count, mb(self.cov_held.bytes),
        )
    }
}

/// Counting lock-free Bloom filter tracking keys present in `Table::shadowed` so hot-path
/// `view_at` cache hits exit with a single atomic load when not covered (`rev#4223`).
const SHADOWED_BLOOM_LEN: usize = 8192;
static SHADOWED_BLOOM: [std::sync::atomic::AtomicU32; SHADOWED_BLOOM_LEN] =
    [const { std::sync::atomic::AtomicU32::new(0) }; SHADOWED_BLOOM_LEN];

#[inline]
fn shadowed_bloom_idx(res: usize) -> usize {
    ((res >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15usize) >> 51) & (SHADOWED_BLOOM_LEN - 1)
}

#[inline]
pub(super) fn maybe_shadowed_fast(res: usize) -> bool {
    res != 0 && SHADOWED_BLOOM[shadowed_bloom_idx(res)].load(Ordering::Acquire) != 0
}

#[inline]
fn shadowed_bloom_inc(res: usize) {
    SHADOWED_BLOOM[shadowed_bloom_idx(res)].fetch_add(1, Ordering::Release);
}

#[inline]
fn shadowed_bloom_dec(res: usize) {
    let slot = &SHADOWED_BLOOM[shadowed_bloom_idx(res)];
    let _ = slot.try_update(Ordering::Release, Ordering::Relaxed, |v| Some(v.saturating_sub(1)));
}

pub(super) struct PromoteResult {
    pub(super) pending_delta: isize,
    pub(super) generation: u64,
    pub(super) va: usize,
    pub(super) src: usize,
    pub(super) size: usize,
    pub(super) paged: bool,
    pub(super) cpu_backed: bool,
    pub(super) known: texture_upload::Known,
    pub(super) was_dead_ended: bool,
    pub(super) was_gpu_written: bool,
    pub(super) force_upload: bool,
    pub(super) cov_target: u64,
    pub(super) cov_large_sampled: u64,
    pub(super) cov_small: u64,
}

pub(super) enum PromoteOutcome {
    NotShadowed,
    RefusedPlacedA,
    Promoted(PromoteResult),
}

/// Diagnostic-only relation between a covering placement's VA range and a shadowed `!placed` entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(in crate::hle::d3d12x) enum SmallCoverKind {
    Equal = 0,
    Contains = 1,
    Partial = 2,
}

/// Diagnostic-only classification of a shadowed `!placed` entry that has no live different-range cover (`rev#4390` §1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(in crate::hle::d3d12x) enum SmallNolcKind {
    /// (a) A live (active) texture with the exact same VA range `[va, end)` exists.
    SameRangeLive = 0,
    /// (b) No live overlap, but at least one other shadowed texture overlaps `[va, end)`.
    ShadowedOnly = 1,
    /// (c) Neither active nor other shadowed textures overlap `[va, end)`.
    NothingOverlaps = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct SmallNolcDiag {
    pub(in crate::hle::d3d12x) kind: SmallNolcKind,
    pub(in crate::hle::d3d12x) in_shadowed_writers: bool,
}

/// Diagnostic-only cover metadata recorded for a shadowed `!placed` entry (`rev#4222` b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct SmallCoverInfo {
    pub(in crate::hle::d3d12x) kind: SmallCoverKind,
    pub(in crate::hle::d3d12x) coverer_written: bool,
}

pub(super) fn classify_small_cover(old_va: usize, old_end: usize, cov_va: usize, cov_end: usize) -> SmallCoverKind {
    if cov_va == old_va && cov_end == old_end {
        SmallCoverKind::Equal
    } else if cov_va <= old_va && cov_end >= old_end {
        SmallCoverKind::Contains
    } else {
        SmallCoverKind::Partial
    }
}

/// Fast-path flag indicating whether `Table::coverer_children` is non-empty so `upload_rounds.rs`
/// avoids locking `TEXTURES` solely for diagnostic coverer-written tracking when empty.
pub(super) static HAS_TRACKED_COVERERS: AtomicBool = AtomicBool::new(false);

/// textures waiting for their first upload
pub(super) static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// raw COM pointers of the title's objects; uploads hold a reference while they run
unsafe impl Send for Entry {}

/// Compact inline source-range record stored in `Table::src_pieces` so `touched_by_into`
/// pre-filters non-overlapping textures in L1 cache without touching `by_res`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SrcPieceEntry {
    res: usize,
    src: usize,
    end: usize,
}

pub(super) struct Table {
    /// Active PC textures (newest at each range) → its place in the title's memory
    pub(super) by_res: BTreeMap<usize, Entry>,
    /// how many of `by_res` the CPU backs (`put_active`, `take_active`): a title has tens of
    /// thousands of textures, and this is asked for at every one it places or releases
    pub(super) cpu_backed: usize,
    /// live textures already counted once as a distinct refused-remap target
    refused_remap_counted: BTreeSet<usize>,
    /// `res -> pending_remap_gen` for textures currently awaiting a deferred budget remap (empty
    /// when nothing is refused; keeps `Entry` compact).
    pub(super) pending_remap_gens: BTreeMap<usize, u64>,
    /// `(res, pending_remap_gen)` pairs invalidated by retirement, overwrite, or shadowing so the
    /// worker can prune only those exact stale entries without an O(pending) snapshot.
    pub(super) stale_pending_remaps: Vec<(usize, u64)>,
    next_pending_remap_gen: u64,
    /// Active `(va, PC texture)` → end address (`va + size`); entries may overlap when a revived
    /// small `!placed` texture coexists beside a target/large coverer (`coexisting_active > 0`).
    by_va: BTreeMap<(usize, usize), usize>,
    max_active_size: usize,
    coexisting_active: usize,
    /// Older overlapped textures kept dormant until released or uncovered when a newer one is released
    pub(super) shadowed: BTreeMap<usize, Entry>,
    /// Shadowed CPU-backed textures that were materialized/revived while still shadowed and need
    /// their CPU bytes uploaded on the next `refresh` pass (`requeue_materialized`).
    pub(super) revived_shadowed_res: BTreeSet<usize>,
    /// Shadowed **large `placed && unmapped`** entries that are still candidates for
    /// `dead_textures::tick()`. Small (`!placed`) entries are routed through `newly_covered_small`
    /// into an O(1) FIFO queue in `dead_textures` so 34k dead small textures never rebuild/sort
    /// per tick (Claude #4170 D). Uses `BTreeSet` so `Table::new()` stays `const`.
    pub(super) dead_candidates: BTreeSet<usize>,
    /// Newly shadowed/revived small (`!placed`) entries `(res, generation, revival_gen)` waiting
    /// to be drained once into `dead_textures::State::pending_small` (O(delta)).
    pub(super) newly_covered_small: Vec<(usize, u64, u64)>,
    /// Shadowed `(va, PC texture)` → end address (may overlap)
    shadowed_by_va: BTreeMap<(usize, usize), usize>,
    /// Shadowed entries that previously had active GPU writers (or had a GPU write dropped while
    /// shadowed), so uncovering them counts `unshadowed_with_writers` accurately.
    shadowed_writers: BTreeSet<usize>,
    /// Timestamp when a shadowed entry was first superseded by a *different* VA range
    /// (`ova != va || oend != end`); exact same-range format aliases stay absent.
    pub(super) shadowed_since: BTreeMap<usize, std::time::Instant>,
    /// Monotonic placement sequence for active entries in `by_res` (paired with `NOT_KEPT_IN_STEP`
    /// to detect whether an overlapping texture is newer than an `Other` committed resource).
    pub(super) active_seq: BTreeMap<usize, u64>,
    /// Largest byte span currently in `shadowed` (bounds range queries)
    max_shadowed_size: usize,
    next_generation: u64,
    /// the active textures by the 1 MiB pieces of their source (`Entry::src`) they cover: which of
    /// them lie under a written page. A title has tens of thousands of textures; a submit asks
    /// about the few its dirty pages touch
    src_pieces: BTreeMap<usize, Vec<SrcPieceEntry>>,
    /// textures whose first upload is still to come (`Entry::pending`; may name ones that went)
    pub(super) pending_res: std::collections::BTreeSet<usize>,
    /// 2 MiB blocks of active CPU-backed textures' sources -> how many cover it: the part of
    /// the watched ranges that textures make (GPU-owned `!cpu_backed` targets are excluded).
    pub(super) coarse: BTreeMap<usize, u32>,
    /// 2 MiB blocks of active CPU-backed textures whose `src` lies inside an unwatchable UMA view
    /// window (`Entry::paged`): never added to `tex_wanted`, but fed into
    /// `mirrors::shown_ranges_for_gpu_blocks` so their backing CPU mirror pool pages stay watched.
    pub(super) view_coarse: BTreeMap<usize, u32>,
    /// 2 MiB GPU-view VA blocks (`Entry::va >> SRC_COARSE_SHIFT`) for active CPU-backed textures
    /// placed inside a paired GPU view (`Entry::in_gpu_view`). Ensures mirror-backed textures keep
    /// coverage even when `!in_view` or `!paged` keeps them out of `view_coarse`, while excluding
    /// unrelated regular `self.coarse` blocks.
    pub(super) gpu_view_coarse: BTreeMap<usize, u32>,
    /// Upload telemetry for live committed fallback entries (empty for normal/placed textures).
    pub(super) fallback_uploads: BTreeMap<usize, FallbackUploadStats>,
    /// Diagnostic-only cover metadata for shadowed `!placed` entries (`rev#4222` b).
    pub(super) small_cover_info: BTreeMap<usize, SmallCoverInfo>,
    /// Active/shadowed coverer `(res, gen)` -> shadowed `!placed` entries waiting for a write signal.
    coverer_children: BTreeMap<(usize, u64), Vec<usize>>,
    next_active_order: u64,
}

/// the size of `Table::coarse`'s blocks (2 MiB, reducing unrelated adjacent watched memory vs 16 MiB)
pub(super) const SRC_COARSE_SHIFT: usize = 21;

/// goes up whenever a block of `Table::coarse`, `Table::view_coarse`, or `Table::gpu_view_coarse`
/// becomes used or unused
pub(super) static COARSE_GEN: AtomicU64 = AtomicU64::new(0);

/// goes up whenever the exact CPU-backed, non-GPU-written texture source span set may change
/// (used by opt-in R4 write-watch claim telemetry).
pub(super) static EXACT_TEX_GEN: AtomicU64 = AtomicU64::new(0);

/// the piece (1 MiB) of an address, for `Table::src_pieces`
const SRC_PIECE_SHIFT: usize = 20;

#[cfg(test)]
thread_local! {
    static TEST_IN_VIEW_WINDOW: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestInViewWindowGuard(Option<bool>);

#[cfg(test)]
impl Drop for TestInViewWindowGuard {
    fn drop(&mut self) {
        TEST_IN_VIEW_WINDOW.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(super) fn set_test_in_view_window(in_view: bool) -> TestInViewWindowGuard {
    let prev = TEST_IN_VIEW_WINDOW.with(|c| c.replace(Some(in_view)));
    TestInViewWindowGuard(prev)
}

/// Whether `src` lies in a view window of unified memory: never watched (`Uma::watch_regions`),
/// so a texture read there (`Entry::paged`) adds no block to `Table::coarse`.
fn in_view_window(src: usize) -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_IN_VIEW_WINDOW.with(|c| c.get()) {
        return v;
    }
    crate::gpu::uma::get().is_some_and(|u| u.is_view(src))
}

impl Table {
    pub(super) const fn new() -> Self {
        Table {
            by_res: BTreeMap::new(),
            cpu_backed: 0,
            refused_remap_counted: BTreeSet::new(),
            pending_remap_gens: BTreeMap::new(),
            stale_pending_remaps: Vec::new(),
            next_pending_remap_gen: 0,
            by_va: BTreeMap::new(),
            max_active_size: 0,
            coexisting_active: 0,
            shadowed: BTreeMap::new(),
            revived_shadowed_res: BTreeSet::new(),
            dead_candidates: BTreeSet::new(),
            newly_covered_small: Vec::new(),
            shadowed_by_va: BTreeMap::new(),
            shadowed_writers: BTreeSet::new(),
            shadowed_since: BTreeMap::new(),
            active_seq: BTreeMap::new(),
            max_shadowed_size: 0,
            next_generation: 0,
            src_pieces: BTreeMap::new(),
            pending_res: std::collections::BTreeSet::new(),
            coarse: BTreeMap::new(),
            view_coarse: BTreeMap::new(),
            gpu_view_coarse: BTreeMap::new(),
            fallback_uploads: BTreeMap::new(),
            small_cover_info: BTreeMap::new(),
            coverer_children: BTreeMap::new(),
            next_active_order: 0,
        }
    }

    fn next_order(&mut self) -> u64 {
        self.next_active_order = self.next_active_order.wrapping_add(1).max(1);
        self.next_active_order
    }

    pub(super) fn put_shadowed(&mut self, res: usize, mut e: Entry) {
        e.ever_covered = true;
        if self.shadowed.insert(res, e).is_none() {
            shadowed_bloom_inc(res);
        }
    }

    pub(super) fn take_shadowed(&mut self, res: usize) -> Option<Entry> {
        let old = self.shadowed.remove(&res)?;
        shadowed_bloom_dec(res);
        Some(old)
    }

    fn record_small_cover(
        &mut self,
        covered_res: usize,
        old_va: usize,
        old_end: usize,
        cov_res: usize,
        cov_gen: u64,
        cov_va: usize,
        cov_end: usize,
    ) {
        let kind = classify_small_cover(old_va, old_end, cov_va, cov_end);
        let need_track = match self.small_cover_info.get_mut(&covered_res) {
            None => {
                self.small_cover_info.insert(
                    covered_res,
                    SmallCoverInfo {
                        kind,
                        coverer_written: false,
                    },
                );
                true
            }
            Some(info) => {
                if info.kind == SmallCoverKind::Partial && kind == SmallCoverKind::Contains {
                    info.kind = SmallCoverKind::Contains;
                }
                !info.coverer_written
            }
        };
        if need_track {
            let children = self.coverer_children.entry((cov_res, cov_gen)).or_default();
            if !children.contains(&covered_res) {
                children.push(covered_res);
            }
            HAS_TRACKED_COVERERS.store(true, Ordering::Relaxed);
        }
    }

    pub(super) fn note_entry_written(&mut self, res: usize, generation: u64) {
        if let Some(e) = self.by_res.get_mut(&res).or_else(|| self.shadowed.get_mut(&res)) {
            if e.generation == generation && !e.ever_written {
                e.ever_written = true;
            }
        }
        if let Some(children) = self.coverer_children.remove(&(res, generation)) {
            for child in children {
                if let Some(info) = self.small_cover_info.get_mut(&child) {
                    info.coverer_written = true;
                }
            }
            if self.coverer_children.is_empty() {
                HAS_TRACKED_COVERERS.store(false, Ordering::Relaxed);
            }
        }
    }

    fn forget_coverer(&mut self, res: usize, generation: u64) {
        if self.coverer_children.remove(&(res, generation)).is_some()
            && self.coverer_children.is_empty()
        {
            HAS_TRACKED_COVERERS.store(false, Ordering::Relaxed);
        }
    }

    pub(super) fn small_cover_info(&self, res: usize) -> Option<SmallCoverInfo> {
        self.small_cover_info.get(&res).copied()
    }

    pub(super) fn link_src(&mut self, res: usize, src: usize, size: usize) -> bool {
        let in_view = in_view_window(src);
        self.link_src_with(res, src, size, in_view);
        in_view
    }

    pub(super) fn link_src_with(&mut self, res: usize, src: usize, size: usize, view_window: bool) {
        let end = src.saturating_add(size);
        let entry = SrcPieceEntry { res, src, end };
        let last_addr = src.saturating_add(size.max(1) - 1);
        for p in (src >> SRC_PIECE_SHIFT)..=(last_addr >> SRC_PIECE_SHIFT) {
            self.src_pieces.entry(p).or_default().push(entry);
        }
        let map = if view_window { &mut self.view_coarse } else { &mut self.coarse };
        for b in (src >> SRC_COARSE_SHIFT)..=(last_addr >> SRC_COARSE_SHIFT) {
            let c = map.entry(b).or_insert(0);
            *c += 1;
            if *c == 1 {
                COARSE_GEN.fetch_add(1, Ordering::Release);
            }
        }
        EXACT_TEX_GEN.fetch_add(1, Ordering::Release);
    }

    pub(super) fn unlink_src(&mut self, res: usize, src: usize, size: usize, view_window: bool) {
        let last_addr = src.saturating_add(size.max(1) - 1);
        for p in (src >> SRC_PIECE_SHIFT)..=(last_addr >> SRC_PIECE_SHIFT) {
            if let Some(v) = self.src_pieces.get_mut(&p) {
                v.retain(|e| e.res != res);
                if v.is_empty() {
                    self.src_pieces.remove(&p);
                }
            }
        }
        let map = if view_window { &mut self.view_coarse } else { &mut self.coarse };
        for b in (src >> SRC_COARSE_SHIFT)..=(last_addr >> SRC_COARSE_SHIFT) {
            let gone = match map.get_mut(&b) {
                Some(c) if *c > 1 => {
                    *c -= 1;
                    false
                }
                Some(_) => true,
                None => false,
            };
            if gone {
                map.remove(&b);
                COARSE_GEN.fetch_add(1, Ordering::Release);
            }
        }
        EXACT_TEX_GEN.fetch_add(1, Ordering::Release);
    }

    /// Sorted, disjoint 4 KiB-aligned exact `[start, end)` CPU source spans of all active
    /// non-paged, non-view, CPU-backed, non-GPU-written textures (used by opt-in R4 claim telemetry).
    pub(super) fn exact_cpu_spans(&self) -> Vec<(usize, usize)> {
        let mut spans: Vec<(usize, usize)> = self
            .by_res
            .values()
            .filter(|e| e.cpu_backed && !e.gpu_written && !e.paged && !e.in_view)
            .filter_map(|e| watched_texture_span(e.src, e.tex.size()))
            .collect();
        spans.sort_unstable();
        merge_touching_spans(spans)
    }

    /// All 2 MiB GPU-view block indices relying on `mirrors` write-watching (`view_coarse` and
    /// `gpu_view_coarse`), excluding unrelated regular non-GPU-view `self.coarse` blocks.
    pub(super) fn mirror_gpu_blocks(&self) -> Vec<usize> {
        let mut blocks: Vec<usize> = self
            .view_coarse
            .keys()
            .chain(self.gpu_view_coarse.keys())
            .copied()
            .collect();
        blocks.sort_unstable();
        blocks.dedup();
        blocks
    }

    /// Append active CPU-backed texture handles whose `[src, src + size)` source range overlaps at
    /// least one sorted dirty page `[p, p + page)` into `out` (may contain duplicates for
    /// multi-piece textures; caller sorts/dedups).
    ///
    /// Uses `src_pieces`'s `[min_va, max_end)` bounds and galloping `BTreeMap::range` +
    /// `partition_point` jumps so non-overlapping dirty pages (e.g. sparse UMA buffers) skip
    /// `src_pieces` in O(log P + log D), and pre-filters inline `(res, src, end)` spans in L1
    /// cache before any `by_res` lookup.
    pub(super) fn touched_by_into(&self, dirty: &[usize], page: usize, out: &mut Vec<usize>) {
        if dirty.is_empty() || self.src_pieces.is_empty() {
            return;
        }
        let page = page.max(1);
        let piece_bytes = 1usize << SRC_PIECE_SHIFT;
        let Some((&first_piece, _)) = self.src_pieces.first_key_value() else { return };
        let Some((&last_piece, _)) = self.src_pieces.last_key_value() else { return };
        let min_va = first_piece << SRC_PIECE_SHIFT;
        let max_end = last_piece.saturating_add(1).saturating_mul(piece_bytes);

        let mut i = dirty.partition_point(|&p| p.saturating_add(page) <= min_va);
        if i >= dirty.len() || dirty[i] >= max_end {
            return;
        }
        let limit = i + dirty[i..].partition_point(|&p| p < max_end);
        let dirty = &dirty[..limit];

        let mut piece = dirty[i] >> SRC_PIECE_SHIFT;
        while i < dirty.len() {
            let Some((&next_piece, entries)) = self.src_pieces.range(piece..).next() else {
                break;
            };
            let piece_start = next_piece << SRC_PIECE_SHIFT;
            let piece_end = next_piece.saturating_add(1).saturating_mul(piece_bytes);
            if dirty[i].saturating_add(page) <= piece_start {
                i += dirty[i..].partition_point(|&p| p.saturating_add(page) <= piece_start);
                if i >= dirty.len() {
                    break;
                }
            }
            if dirty[i] >= piece_end {
                piece = dirty[i] >> SRC_PIECE_SHIFT;
                continue;
            }
            let j = i + dirty[i..].partition_point(|&p| p < piece_end);
            let piece_dirty = &dirty[i..j];
            let d_lo = piece_dirty[0];
            let d_hi = piece_dirty[piece_dirty.len() - 1].saturating_add(page);
            if piece_dirty.len() == 1 {
                for e in entries {
                    if e.src < d_hi && e.end > d_lo {
                        out.push(e.res);
                    }
                }
            } else {
                for e in entries {
                    if e.src >= d_hi || e.end <= d_lo {
                        continue;
                    }
                    let k = piece_dirty.partition_point(|&p| p.saturating_add(page) <= e.src);
                    if piece_dirty.get(k).is_some_and(|&p| p < e.end) {
                        out.push(e.res);
                    }
                }
            }
            i = if piece_dirty[piece_dirty.len() - 1].saturating_add(page) > piece_end {
                j - 1
            } else {
                j
            };
            let Some(next) = next_piece.checked_add(1) else {
                break;
            };
            piece = next;
        }
    }

    /// The textures (active) whose source the dirty pages `dirty` (sorted) overlap (4 KiB page).
    #[cfg(test)]
    pub(super) fn touched_by(&self, dirty: &[usize]) -> std::collections::BTreeSet<usize> {
        let mut out = Vec::new();
        self.touched_by_into(dirty, 0x1000, &mut out);
        out.into_iter().collect()
    }

    fn link_gpu_view_va(&mut self, e: &Entry) {
        if e.cpu_backed && e.in_gpu_view {
            let last_va = e.va.saturating_add((e.tex.size() as usize).max(1) - 1);
            for b in (e.va >> SRC_COARSE_SHIFT)..=(last_va >> SRC_COARSE_SHIFT) {
                let c = self.gpu_view_coarse.entry(b).or_insert(0);
                *c += 1;
                if *c == 1 {
                    COARSE_GEN.fetch_add(1, Ordering::Release);
                }
            }
        }
    }

    fn unlink_gpu_view_va(&mut self, e: &Entry) {
        if e.cpu_backed && e.in_gpu_view {
            let last_va = e.va.saturating_add((e.tex.size() as usize).max(1) - 1);
            for b in (e.va >> SRC_COARSE_SHIFT)..=(last_va >> SRC_COARSE_SHIFT) {
                let gone = match self.gpu_view_coarse.get_mut(&b) {
                    Some(c) if *c > 1 => {
                        *c -= 1;
                        false
                    }
                    Some(_) => true,
                    None => false,
                };
                if gone {
                    self.gpu_view_coarse.remove(&b);
                    COARSE_GEN.fetch_add(1, Ordering::Release);
                }
            }
        }
    }

    /// `by_res` gets and loses its entries here alone, with the count of those the CPU backs.
    fn put_active(&mut self, res: usize, e: Entry) {
        self.cpu_backed += usize::from(e.cpu_backed);
        self.max_active_size = self.max_active_size.max(e.tex.size() as usize);
        self.link_gpu_view_va(&e);
        let new_track = e.revive_track.clone();
        if let Some(before) = self.by_res.insert(res, e) {
            self.cpu_backed -= usize::from(before.cpu_backed);
            self.unlink_gpu_view_va(&before);
            if let Some(old_track) = before.revive_track {
                if new_track.as_ref().is_none_or(|n| !Arc::ptr_eq(&old_track, n)) {
                    unregister_revive_track(res);
                }
            }
        }
    }

    fn take_active(&mut self, res: usize) -> Option<Entry> {
        let mut e = self.by_res.remove(&res)?;
        self.cpu_backed -= usize::from(e.cpu_backed);
        self.unlink_gpu_view_va(&e);
        if e.revive_track.take().is_some() {
            unregister_revive_track(res);
        }
        if self.by_res.is_empty() {
            self.max_active_size = 0;
            self.coexisting_active = 0;
        }
        Some(e)
    }

    /// Log-only snapshot splitting materialized `small->committed` entries (`rev#4230` Items 1-2).
    pub(super) fn small_committed_gauge_snapshot(&self, entries: &[(usize, u64)], now_ms: u64) -> SmallCommittedGauge {
        let mut g = SmallCommittedGauge::default();
        for &(res, bytes) in entries {
            g.total.add(bytes);
            if self.shadowed.contains_key(&res) {
                g.cov_held.add(bytes);
                continue;
            }
            let Some(e) = self.by_res.get(&res) else {
                g.other.add(bytes);
                continue;
            };
            if !e.ever_covered {
                g.never_cov.add(bytes);
                continue;
            }
            let Some(track) = e.revive_track.as_ref() else {
                g.uncov.add(bytes);
                continue;
            };
            let age_ms = now_ms.saturating_sub(track.last_hit_ms.load(Ordering::Acquire));
            let ups = track.uploads_since_last_hit();
            let va = e.va;
            let end = va.saturating_add(e.tex.size() as usize);
            let mut has_large_or_tgt = false;
            let mut has_same_rng = false;
            for (ova, ores, oend) in self.active_overlaps(va, end) {
                if ores == res {
                    continue;
                }
                if let Some(o) = self.by_res.get(&ores) {
                    if !o.cpu_backed || o.target || o.gpu_written || o.placed {
                        has_large_or_tgt = true;
                        break;
                    }
                    if ova == va && oend == end {
                        has_same_rng = true;
                    }
                }
            }
            if has_large_or_tgt {
                if g.rev_large_tgt.add(bytes, age_ms) == 2 {
                    g.rev_large_tgt_old_up.add(bytes, ups);
                }
            } else if has_same_rng {
                if g.rev_same_rng.add(bytes, age_ms) == 2 {
                    g.rev_same_rng_old_up.add(bytes, ups);
                }
            } else {
                g.rev_alone.add(bytes, age_ms);
            }
        }
        g
    }

    /// Mark an active placed texture unmapped after a budget-refused remap, returning
    /// `Some((pending_remap_gen, first_time_refused))` if it is still active at `expected_gen`. If
    /// it was shadowed while the remap was in flight, preserves `unmapped = true` on the shadowed
    /// entry and returns `None` so it is not queued for active retry.
    pub(super) fn mark_pending_remap(&mut self, res: usize, expected_gen: Option<u64>) -> Option<(u64, bool)> {
        if let Some(e) = self.by_res.get_mut(&res).filter(|e| expected_gen.is_none_or(|g| e.generation == g)) {
            e.unmapped = true;
            self.next_pending_remap_gen = self.next_pending_remap_gen.wrapping_add(1).max(1);
            let pgen = self.next_pending_remap_gen;
            self.pending_remap_gens.insert(res, pgen);
            let first = self.refused_remap_counted.insert(res);
            return Some((pgen, first));
        }
        if let Some(e) = self.shadowed.get_mut(&res).filter(|e| expected_gen.is_none_or(|g| e.generation == g)) {
            // Re-shadowed while our remap was in flight; keep `unmapped = true` so uncovering
            // later triggers a remap even if shadowed by a same-range alias.
            e.unmapped = true;
        }
        None
    }

    /// Whether a placed entry covering `[va, end)` shares tiles with any overlapping active placed entry.
    pub(super) fn shares_tiles_with_active(&self, res: usize, va: usize, end: usize, placed: bool) -> bool {
        placed
            && self
                .active_overlaps(va, end)
                .into_iter()
                .any(|(_, ores, _)| ores != res && self.by_res.get(&ores).is_some_and(|o| o.placed))
    }

    pub(super) fn is_active_pending_remap(&self, res: usize, pgen: u64) -> bool {
        self.pending_remap_gens.get(&res).copied() == Some(pgen)
            && self.by_res.get(&res).is_some_and(|e| e.unmapped)
    }

    fn has_active_overlap(&self, va: usize, end: usize) -> bool {
        if self.coexisting_active > 0 {
            if end <= va {
                return false;
            }
            let lo = va.saturating_sub(self.max_active_size);
            return self.by_va.range((lo, 0)..(end, 0)).any(|(_, &oend)| oend > va);
        }
        if let Some((_, &oend)) = self.by_va.range(..(va, 0)).next_back() {
            if oend > va {
                return true;
            }
        }
        end > va && self.by_va.range((va, 0)..(end, 0)).next().is_some()
    }

    pub(super) fn active_overlaps(&self, va: usize, end: usize) -> Vec<(usize, usize, usize)> {
        if self.coexisting_active > 0 {
            if end <= va {
                return Vec::new();
            }
            let lo = va.saturating_sub(self.max_active_size);
            return self
                .by_va
                .range((lo, 0)..(end, 0))
                .filter(|&(_, &oend)| oend > va)
                .map(|(&(ova, ores), &oend)| (ova, ores, oend))
                .collect();
        }
        let mut out = Vec::new();
        for (&(ova, ores), &oend) in self.by_va.range(..(va, 0)).rev() {
            if oend <= va {
                break;
            }
            out.push((ova, ores, oend));
        }
        if end > va {
            for (&(ova, ores), &oend) in self.by_va.range((va, 0)..(end, 0)) {
                out.push((ova, ores, oend));
            }
        }
        out
    }

    pub(super) fn shadowed_overlaps(&self, va: usize, end: usize) -> Vec<(usize, usize, usize)> {
        if self.shadowed.is_empty() || end <= va {
            return Vec::new();
        }
        let lo = va.saturating_sub(self.max_shadowed_size);
        self.shadowed_by_va
            .range((lo, 0)..(end, 0))
            .filter(|&(_, &send)| send > va)
            .map(|(&(sva, sres), &send)| (sva, sres, send))
            .collect()
    }

    /// Permanently retire active and shadowed entries overlapping `[va, end)` (used when a
    /// GPU-owned render target / depth / UAV overwrites the address range). Returns
    /// `(pending_delta, retired_count, placed_res_to_unmap)`.
    pub(super) fn retire_range(&mut self, va: usize, end: usize) -> (isize, usize, Vec<usize>) {
        let (mut pending_delta, mut retired, mut to_unmap) = (0isize, 0usize, Vec::new());
        for (ova, ores, _) in self.active_overlaps(va, end) {
            self.by_va.remove(&(ova, ores));
            if let Some(old) = self.take_active(ores) {
                self.refused_remap_counted.remove(&ores);
                self.shadowed_writers.remove(&ores);
                self.dead_candidates.remove(&ores);
                self.active_seq.remove(&ores);
                if let Some(pgen) = self.pending_remap_gens.remove(&ores) {
                    self.stale_pending_remaps.push((ores, pgen));
                }
                self.fallback_uploads.remove(&ores);
                self.small_cover_info.remove(&ores);
                self.forget_coverer(ores, old.generation);
                if old.cpu_backed {
                    self.unlink_src(ores, old.src, old.tex.size() as usize, old.in_view);
                }
                if old.pending {
                    pending_delta -= 1;
                }
                if old.placed && !old.unmapped {
                    to_unmap.push(ores);
                }
                retired += 1;
            }
        }
        for (sva, sres, _) in self.shadowed_overlaps(va, end) {
            self.shadowed_by_va.remove(&(sva, sres));
            if let Some(old) = self.take_shadowed(sres) {
                self.refused_remap_counted.remove(&sres);
                self.shadowed_writers.remove(&sres);
                self.revived_shadowed_res.remove(&sres);
                self.shadowed_since.remove(&sres);
                self.dead_candidates.remove(&sres);
                if let Some(pgen) = self.pending_remap_gens.remove(&sres) {
                    self.stale_pending_remaps.push((sres, pgen));
                }
                self.fallback_uploads.remove(&sres);
                self.small_cover_info.remove(&sres);
                self.forget_coverer(sres, old.generation);
                if old.placed && !old.unmapped {
                    to_unmap.push(sres);
                }
                retired += 1;
            }
        }
        if self.shadowed.is_empty() {
            self.max_shadowed_size = 0;
        }
        (pending_delta, retired, to_unmap)
    }

    /// Insert `res`, shadowing older active entries whose memory `[va, va + size)` it overlaps so
    /// dead placements never re-upload over shared `vram::Pages` tiles (two committed resources
    /// with the exact same range may coexist as format aliases). Placed entries superseded by a
    /// *different* range are returned in `to_unmap` so their unshared tiles return to the pool;
    /// exact same-range entries stay mapped because they already share every tile.
    pub(super) fn insert(&mut self, res: usize, entry: Entry) -> (isize, Vec<usize>) {
        self.insert_at(res, entry, std::time::Instant::now())
    }

    pub(super) fn insert_at(&mut self, res: usize, mut entry: Entry, now: std::time::Instant) -> (isize, Vec<usize>) {
        self.refused_remap_counted.remove(&res);
        self.shadowed_writers.remove(&res);
        self.shadowed_since.remove(&res);
        self.dead_candidates.remove(&res);
        self.active_seq.remove(&res);
        self.small_cover_info.remove(&res);
        let va = entry.va;
        let end = va.saturating_add(entry.tex.size() as usize);
        let mut pending_delta = 0isize;
        let mut to_unmap = Vec::new();
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        entry.generation = self.next_generation;
        let cov_gen = entry.generation;
        if let Some(old) = self.take_active(res) {
            self.forget_coverer(res, old.generation);
            if let Some(pgen) = self.pending_remap_gens.remove(&res) {
                self.stale_pending_remaps.push((res, pgen));
            }
            if old.cpu_backed {
                self.unlink_src(res, old.src, old.tex.size() as usize, old.in_view);
            }
            self.by_va.remove(&(old.va, res));
            if old.pending {
                pending_delta -= 1;
            }
        }
        if let Some(old) = self.take_shadowed(res) {
            self.forget_coverer(res, old.generation);
            self.revived_shadowed_res.remove(&res);
            if let Some(pgen) = self.pending_remap_gens.remove(&res) {
                self.stale_pending_remaps.push((res, pgen));
            }
            self.shadowed_by_va.remove(&(old.va, res));
        }
        for (ova, ores, oend) in self.active_overlaps(va, end) {
            if !entry.placed && ova == va && oend == end && self.by_res.get(&ores).is_some_and(|e| !e.placed) {
                continue;
            }
            self.by_va.remove(&(ova, ores));
            self.active_seq.remove(&ores);
            if let Some(mut old) = self.take_active(ores) {
                if let Some(&pgen) = self.pending_remap_gens.get(&ores) {
                    self.stale_pending_remaps.push((ores, pgen));
                }
                if old.cpu_backed {
                    self.unlink_src(ores, old.src, old.tex.size() as usize, old.in_view);
                }
                if old.pending {
                    pending_delta -= 1;
                }
                if old.gpu_writers.iter().any(Option::is_some) {
                    self.shadowed_writers.insert(ores);
                }
                old.gpu_writers.clear();
                if ova != va || oend != end {
                    self.shadowed_since.insert(ores, now);
                } else {
                    self.shadowed_since.remove(&ores);
                    self.small_cover_info.remove(&ores);
                }
                if old.placed && !old.unmapped && (ova != va || oend != end) {
                    old.unmapped = true;
                    to_unmap.push(ores);
                }
                old.revived_while_shadowed = false;
                self.revived_shadowed_res.remove(&ores);
                if old.placed && entry.placed {
                    texture_upload::inherit(&entry.known, &old.known);
                }
                self.max_shadowed_size = self.max_shadowed_size.max(oend.saturating_sub(ova));
                let is_large_cand =
                    !old.dead_ended && old.cpu_backed && !old.target && old.placed && old.unmapped;
                let record_small_diag = !old.placed && (ova != va || oend != end);
                let is_small_cand = !old.dead_ended
                    && old.cpu_backed
                    && !old.target
                    && !old.placed
                    && (ova != va || oend != end)
                    && crate::hle::d3d12x::vram::dead_textures::small_candidates_active();
                let small_pair = is_small_cand.then_some((ores, old.generation, old.revival_gen));
                self.shadowed_by_va.insert((ova, ores), oend);
                self.put_shadowed(ores, old);
                if record_small_diag {
                    self.record_small_cover(ores, ova, oend, res, cov_gen, va, end);
                }
                if is_large_cand {
                    self.dead_candidates.insert(ores);
                } else if let Some(item) = small_pair {
                    self.newly_covered_small.push(item);
                }
            }
        }
        // Also release tiles of any already-shadowed exact-range sibling now overwritten by a
        // different range (e.g. A and B shared an unaligned range, then C overwrites both).
        for (sva, sres, send) in self.shadowed_overlaps(va, end) {
            if sva != va || send != end {
                let inserted_since = !self.shadowed_since.contains_key(&sres);
                self.shadowed_since.entry(sres).or_insert(now);
                let mut add_large = false;
                let mut add_small = None;
                let mut record_small_diag = false;
                if let Some(old) = self.shadowed.get_mut(&sres) {
                    if old.placed && !old.unmapped {
                        old.unmapped = true;
                        to_unmap.push(sres);
                    }
                    if !old.dead_ended && old.cpu_backed && !old.target {
                        if old.placed && old.unmapped {
                            add_large = true;
                        } else if !old.placed {
                            record_small_diag = true;
                            if inserted_since
                                && crate::hle::d3d12x::vram::dead_textures::small_candidates_active()
                            {
                                add_small = Some((sres, old.generation, old.revival_gen));
                            }
                        }
                    }
                }
                if record_small_diag {
                    self.record_small_cover(sres, sva, send, res, cov_gen, va, end);
                }
                if add_large {
                    self.dead_candidates.insert(sres);
                } else if let Some(item) = add_small {
                    self.newly_covered_small.push(item);
                }
            }
        }
        if entry.pending {
            pending_delta += 1;
            self.pending_res.insert(res);
        }
        self.by_va.insert((va, res), end);
        entry.active_order = self.next_order();
        let seq = PLACEMENT_SEQ.fetch_add(1, Ordering::Relaxed);
        self.active_seq.insert(res, seq);
        let (src, size) = (entry.src, entry.tex.size() as usize);
        if entry.cpu_backed {
            entry.in_view = self.link_src(res, src, size);
        } else {
            entry.in_view = false;
        }
        if !entry.placed && entry.committed_reason.fallback_log_slot().is_some() {
            let array_mip_tail = entry.tex.texels().is_some_and(|s| {
                s.array > 1 && s.depth == 0 && (s.chain.levels.len() > 1 || s.chain.levels.iter().any(|l| l.tail.is_some()))
            });
            self.fallback_uploads.insert(
                res,
                FallbackUploadStats {
                    generation: entry.generation,
                    array_mip_tail,
                    uploaded: false,
                    uploaded_nonzero: false,
                    uploaded_bytes: 0,
                },
            );
        } else {
            self.fallback_uploads.remove(&res);
        }
        entry.revive_track = Some(register_revive_track(res, revive_now_ms()));
        self.put_active(res, entry);
        (pending_delta, to_unmap)
    }

    /// Remove `res` on COM release, reactivating any shadowed older textures it uncovered (newest
    /// first). Returns `(was_present, pending_delta, unmapped_res_to_remap, uniform_state)`.
    #[cfg(test)]
    pub(super) fn remove(&mut self, res: usize) -> (bool, isize, Vec<usize>, Option<D3D12_RESOURCE_STATES>) {
        let (present, _, delta, to_remap, st) = self.remove_with_pending(res);
        (present, delta, to_remap, st)
    }

    /// Same as `remove`, also returning whether `res` had an active/shadowed `pending_remap_gen`
    /// so `forget()` can skip locking `PENDING_REMAPS` for non-refused textures.
    pub(super) fn remove_with_pending(
        &mut self,
        res: usize,
    ) -> (bool, bool, isize, Vec<usize>, Option<D3D12_RESOURCE_STATES>) {
        self.refused_remap_counted.remove(&res);
        self.shadowed_writers.remove(&res);
        self.dead_candidates.remove(&res);
        let was_pending = self.pending_remap_gens.remove(&res).is_some();
        if let Some(old) = self.take_shadowed(res) {
            self.revived_shadowed_res.remove(&res);
            self.shadowed_since.remove(&res);
            self.small_cover_info.remove(&res);
            self.forget_coverer(res, old.generation);
            self.fallback_uploads.remove(&res);
            self.shadowed_by_va.remove(&(old.va, res));
            if self.shadowed.is_empty() {
                self.max_shadowed_size = 0;
            }
            let st = (old.states.len() == 1).then(|| old.states[0]);
            return (true, was_pending, 0, Vec::new(), st);
        }
        let Some(old) = self.take_active(res) else { return (false, was_pending, 0, Vec::new(), None) };
        self.active_seq.remove(&res);
        self.small_cover_info.remove(&res);
        self.forget_coverer(res, old.generation);
        self.fallback_uploads.remove(&res);
        if old.cpu_backed {
            self.unlink_src(res, old.src, old.tex.size() as usize, old.in_view);
        }
        let st = (old.states.len() == 1).then(|| old.states[0]);
        self.by_va.remove(&(old.va, res));
        let mut pending_delta = if old.pending { -1 } else { 0 };
        let va = old.va;
        let end = va.saturating_add(old.tex.size() as usize);
        let mut cands: Vec<(u64, usize, usize, usize)> = self
            .shadowed_overlaps(va, end)
            .into_iter()
            .filter_map(|(sva, sres, send)| self.shadowed.get(&sres).map(|e| (e.active_order.max(e.generation), sres, sva, send)))
            .collect();
        cands.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let mut to_remap = Vec::new();
        for (_, sres, sva, send) in cands {
            if self.has_active_overlap(sva, send) {
                continue;
            }
            self.shadowed_by_va.remove(&(sva, sres));
            self.shadowed_since.remove(&sres);
            self.small_cover_info.remove(&sres);
            self.dead_candidates.remove(&sres);
            if let Some(mut e) = self.take_shadowed(sres) {
                self.revived_shadowed_res.remove(&sres);
                let was_revived_while_shadowed = std::mem::take(&mut e.revived_while_shadowed);
                e.dead_ended = false;
                e.revival_gen = e.revival_gen.wrapping_add(1);
                // (the one that lay over it may have been uploaded over the same video memory)
                texture_upload::forget(&e.known);
                self.pending_remap_gens.remove(&sres);
                let had_live_writers = e.gpu_writers.iter().any(Option::is_some);
                e.gpu_writers.clear();
                let had_shadowed_writers = self.shadowed_writers.remove(&sres);
                if had_live_writers || had_shadowed_writers {
                    note_unshadowed_with_writers(e.tex.size());
                }
                // A newer overlapping texture owned this address while `e` was shadowed, so any
                // prior GPU write on `e` is stale: CPU memory wins on reactivation instead of
                // downloading stale/remapped VRAM tiles back into coherent RAM.
                if e.cpu_backed && e.gpu_written {
                    e.gpu_written = false;
                    e.pending = true;
                    EXACT_TEX_GEN.fetch_add(1, Ordering::Release);
                }
                if was_revived_while_shadowed && e.cpu_backed && !e.gpu_written {
                    // A shadow-time refresh cleared `pending` and may have read the covering
                    // texture's bytes; upload whole again now that `e` is uncovered.
                    e.pending = true;
                }
                if e.unmapped {
                    e.unmapped = false;
                    to_remap.push(sres);
                    // (one the CPU does not back is never uploaded, so it would stay pending)
                    if e.cpu_backed && !e.gpu_written {
                        e.pending = true;
                    }
                }
                if e.pending {
                    pending_delta += 1;
                }
                self.by_va.insert((sva, sres), send);
                let seq = PLACEMENT_SEQ.fetch_add(1, Ordering::Relaxed);
                self.active_seq.insert(sres, seq);
                let (src, size) = (e.src, e.tex.size() as usize);
                if e.cpu_backed {
                    e.in_view = self.link_src(sres, src, size);
                } else {
                    e.in_view = false;
                }
                if e.pending {
                    self.pending_res.insert(sres);
                }
                self.put_active(sres, e);
            }
        }
        if self.shadowed.is_empty() {
            self.max_shadowed_size = 0;
        }
        (true, was_pending, pending_delta, to_remap, st)
    }

    /// Safely revive a shadowed `!placed` texture on a `view_at` cache hit (`rev#4226` Points 2-3):
    /// - Refuses `placed` A (counted only, never promoted).
    /// - Never unmaps anything.
    /// - Leaves any overlapping `!cpu_backed`, `target`, `gpu_written`, or large `placed` coverer
    ///   active beside A (maintaining `coexisting_active` so future overlap checks stay exact).
    /// - Preserves `entry.gpu_written` so caller only replaces GPU content if CPU pages changed.
    pub(super) fn promote_shadowed_to_active(&mut self, res: usize, now: std::time::Instant) -> PromoteOutcome {
        let Some(existing) = self.shadowed.get(&res) else {
            return PromoteOutcome::NotShadowed;
        };
        if existing.placed {
            return PromoteOutcome::RefusedPlacedA;
        }
        let Some(mut entry) = self.take_shadowed(res) else {
            return PromoteOutcome::NotShadowed;
        };
        let va = entry.va;
        let size = entry.tex.size() as usize;
        let end = va.saturating_add(size);
        let cov_gen = entry.generation;
        self.shadowed_by_va.remove(&(va, res));
        self.shadowed_since.remove(&res);
        self.small_cover_info.remove(&res);
        self.dead_candidates.remove(&res);
        self.revived_shadowed_res.remove(&res);
        self.refused_remap_counted.remove(&res);
        self.shadowed_writers.remove(&res);
        if self.shadowed.is_empty() {
            self.max_shadowed_size = 0;
        }
        let mut pending_delta = 0isize;
        let (mut cov_target, mut cov_large_sampled, mut cov_small) = (0u64, 0u64, 0u64);
        let mut coexisted = false;
        for (ova, ores, oend) in self.active_overlaps(va, end) {
            if ores == res {
                continue;
            }
            let Some(old_ref) = self.by_res.get(&ores) else {
                continue;
            };
            if !old_ref.cpu_backed || old_ref.target || old_ref.gpu_written {
                // Leave targets / GPU-written / non-CPU-backed coverers completely intact.
                cov_target += 1;
                coexisted = true;
                continue;
            }
            if old_ref.placed {
                // Leave large placed sampled coverers active with their tiles and uploads intact.
                cov_large_sampled += 1;
                coexisted = true;
                continue;
            }
            cov_small += 1;
            if ova == va && oend == end {
                continue;
            }
            self.by_va.remove(&(ova, ores));
            self.active_seq.remove(&ores);
            if let Some(mut old) = self.take_active(ores) {
                if let Some(&pgen) = self.pending_remap_gens.get(&ores) {
                    self.stale_pending_remaps.push((ores, pgen));
                }
                if old.cpu_backed {
                    self.unlink_src(ores, old.src, old.tex.size() as usize, old.in_view);
                }
                if old.pending {
                    pending_delta -= 1;
                }
                old.gpu_writers.clear();
                self.shadowed_since.insert(ores, now);
                old.revived_while_shadowed = false;
                self.revived_shadowed_res.remove(&ores);
                self.max_shadowed_size = self.max_shadowed_size.max(oend.saturating_sub(ova));
                let is_small_cand = !old.dead_ended
                    && old.cpu_backed
                    && !old.target
                    && !old.placed
                    && crate::hle::d3d12x::vram::dead_textures::small_candidates_active();
                let small_pair = is_small_cand.then_some((ores, old.generation, old.revival_gen));
                self.shadowed_by_va.insert((ova, ores), oend);
                self.put_shadowed(ores, old);
                self.record_small_cover(ores, ova, oend, res, cov_gen, va, end);
                if let Some(item) = small_pair {
                    self.newly_covered_small.push(item);
                }
            }
        }
        if coexisted {
            self.coexisting_active = self.coexisting_active.saturating_add(1);
        }
        let was_dead_ended = std::mem::take(&mut entry.dead_ended);
        let was_revived_while_shadowed = std::mem::take(&mut entry.revived_while_shadowed);
        let was_gpu_written = entry.gpu_written;
        entry.revival_gen = entry.revival_gen.wrapping_add(1);
        entry.active_order = self.next_order();
        let force_upload = was_dead_ended || was_revived_while_shadowed;
        let known = Arc::clone(&entry.known);
        let src = entry.src;
        let paged = entry.paged;
        let cpu_backed = entry.cpu_backed;
        if force_upload && cpu_backed && !was_gpu_written {
            entry.pending = true;
            texture_upload::unknown(&entry.known);
        }
        if entry.pending {
            pending_delta += 1;
            self.pending_res.insert(res);
        }
        self.by_va.insert((va, res), end);
        let seq = PLACEMENT_SEQ.fetch_add(1, Ordering::Relaxed);
        self.active_seq.insert(res, seq);
        if entry.cpu_backed {
            entry.in_view = self.link_src(res, src, size);
        } else {
            entry.in_view = false;
        }
        entry.revive_track = Some(register_revive_track(res, revive_now_ms()));
        self.put_active(res, entry);
        PromoteOutcome::Promoted(PromoteResult {
            pending_delta,
            generation: cov_gen,
            va,
            src,
            size,
            paged,
            cpu_backed,
            known,
            was_dead_ended,
            was_gpu_written,
            force_upload,
            cov_target,
            cov_large_sampled,
            cov_small,
        })
    }

    pub(super) fn note_shadowed_write_dropped(&mut self, res: usize) {
        self.shadowed_writers.insert(res);
    }

    pub(super) fn get_mut(&mut self, res: usize) -> Option<&mut Entry> {
        let Self { by_res, shadowed, .. } = self;
        by_res.get_mut(&res).or_else(|| shadowed.get_mut(&res))
    }

    /// Diagnostic helper for unit tests: count and bytes of live committed sampled textures in the table.
    #[cfg(test)]
    pub(super) fn committed_bytes_for(&self, device: usize) -> (usize, u64) {
        self.by_res.values().chain(self.shadowed.values()).filter(|e| e.device == device && !e.placed)
            .fold((0usize, 0u64), |(n, bytes), e| (n.saturating_add(1), bytes.saturating_add(e.committed_bytes)))
    }

    pub(super) fn committed_histogram_for(&self, device: usize) -> CommittedHistogram {
        let mut h = CommittedHistogram::default();
        for (&res, e) in self.by_res.iter().chain(self.shadowed.iter()) {
            if e.device == device && !e.placed && e.committed_bytes > 0 {
                let fb = self.fallback_uploads.get(&res).copied();
                h.record(e.committed_bytes, e.tex.size(), e.committed_reason, fb);
            }
        }
        h
    }

    pub(super) fn record_fallback_upload(&mut self, res: usize, generation: u64, bytes: u64, nonzero: bool) {
        if let Some(st) = self.fallback_uploads.get_mut(&res) {
            if st.generation == generation {
                st.uploaded = true;
                st.uploaded_bytes = st.uploaded_bytes.saturating_add(bytes);
                if nonzero {
                    st.uploaded_nonzero = true;
                }
            }
        }
    }

    pub(super) fn dead_since(&self, res: usize) -> Option<std::time::Instant> {
        self.shadowed_since.get(&res).copied()
    }

    pub(super) fn has_live_different_cover(&self, res: usize, va: usize, end: usize) -> bool {
        self.active_overlaps(va, end)
            .into_iter()
            .any(|(ova, ores, oend)| ores != res && (ova != va || oend != end))
    }

    pub(super) fn classify_nolc(&self, res: usize, va: usize, end: usize) -> SmallNolcDiag {
        let kind = if self
            .active_overlaps(va, end)
            .into_iter()
            .any(|(ova, ores, oend)| ores != res && ova == va && oend == end)
        {
            SmallNolcKind::SameRangeLive
        } else if self
            .shadowed_overlaps(va, end)
            .into_iter()
            .any(|(_, ores, _)| ores != res)
        {
            SmallNolcKind::ShadowedOnly
        } else {
            SmallNolcKind::NothingOverlaps
        };
        SmallNolcDiag {
            kind,
            in_shadowed_writers: self.shadowed_writers.contains(&res),
        }
    }

    pub(super) fn has_newer_different_overlap(&self, res: usize, va: usize, end: usize, my_seq: u64) -> bool {
        self.active_overlaps(va, end).into_iter().any(|(ova, ores, oend)| {
            ores != res
                && (ova != va || oend != end)
                && self.active_seq.get(&ores).copied().unwrap_or(0) > my_seq
        })
    }

    /// Returns `(active_newer, shadowed_newer)` for any other resource overlapping `[va, end)` in
    /// `by_va` (active) or `shadowed_by_va` (shadowed) that is newer than `(my_generation, my_seq)`.
    pub(super) fn newer_overlap_kind(&self, res: usize, va: usize, end: usize, my_generation: u64, my_seq: u64) -> (bool, bool) {
        if end <= va {
            return (false, false);
        }
        let active = self.active_overlaps(va, end).into_iter().any(|(_, ores, _)| {
            ores != res && (
                self.by_res.get(&ores).is_some_and(|e| e.generation > my_generation)
                    || self.active_seq.get(&ores).copied().unwrap_or(0) > my_seq
            )
        });
        let shadowed = self.shadowed_overlaps(va, end).into_iter().any(|(_, ores, _)| {
            ores != res && self.shadowed.get(&ores).is_some_and(|e| e.generation > my_generation)
        });
        (active, shadowed)
    }

    /// True if ANY other resource overlapping `[va, end)` in either `by_va` (active) or
    /// `shadowed_by_va` (shadowed) is newer than `(my_generation, my_seq)` (used by the
    /// default-off read-only deferred SRV census, `rev#4204` §6).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn has_newer_overlap(&self, res: usize, va: usize, end: usize, my_generation: u64, my_seq: u64) -> bool {
        let (a, s) = self.newer_overlap_kind(res, va, end, my_generation, my_seq);
        a || s
    }

    pub(super) fn overlapping(&self, va: usize, len: usize) -> Vec<(usize, usize)> {
        self.active_overlaps(va, va.saturating_add(len)).into_iter().take(4).map(|(ova, ores, _)| (ores, ova)).collect()
    }
}

pub(super) fn adjust_pending(delta: isize) {
    if delta > 0 {
        PENDING.fetch_add(delta as usize, Ordering::Relaxed);
    } else if delta < 0 {
        PENDING.fetch_sub((-delta) as usize, Ordering::Relaxed);
    }
}

pub(super) unsafe fn clone_resources(ptrs: &[usize]) -> Vec<ID3D12Resource> {
    ptrs.iter()
        .filter_map(|&raw| {
            let p = raw as *mut c_void;
            ID3D12Resource::from_raw_borrowed(&p).map(|r| r.clone())
        })
        .collect()
}

#[cfg(test)]
mod touched_by_tests {
    #![cfg(feature = "t-d3d12x-sparse")]
    use super::*;

    fn brute_force_matches(entries: &[(usize, usize, usize)], dirty: &[usize], page: usize) -> BTreeSet<usize> {
        let mut want = BTreeSet::new();
        for &(res, src, size) in entries {
            let i = dirty.partition_point(|&p| p.saturating_add(page) <= src);
            if dirty.get(i).is_some_and(|&p| p < src.saturating_add(size)) {
                want.insert(res);
            }
        }
        want
    }

    #[test]
    fn has_newer_overlap_checks_both_active_and_shadowed_ranges() {
        let mut t = Table::new();
        let tex = Arc::new(xg::Texture::new(&super::tests::console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
        let mk = |va: usize, gen: u64| Entry {
            device: 1,
            committed_bytes: 0,
            committed_reason: CommittedReason::None,
            va,
            src: va,
            in_gpu_view: false,
            in_view: false,
            tex: Arc::clone(&tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written: false,
            gpu_writers: Vec::new(),
            cpu_backed: true,
            placed: true,
            unmapped: false,
            generation: gen,
            paged: false,
            written_call: 0,
            known: Default::default(),
            target: false,
            dead_ended: false,
            revival_gen: 0,
            revived_while_shadowed: false,
            ever_written: false,
            active_order: 0,
            ever_covered: false,
            revive_track: None,
        };
        let va = 0x7000_0000usize;
        let end = va + tex.size() as usize;
        // 1. Disjoint or older overlap -> false.
        let _ = t.insert(1, mk(va, 1));
        assert!(!t.has_newer_overlap(1, va, end, 1, 1));
        // 2. Newer active overlap in `by_va` -> true.
        let _ = t.insert(2, mk(va, 2));
        assert!(t.shadowed.contains_key(&1));
        assert!(t.has_newer_overlap(1, va, end, 1, 0));
        assert!(!t.has_newer_overlap(2, va, end, 2, 2));
        // 3. Remove active `2` so `1` uncovers; insert a newer shadowed entry `3` directly in
        //    `shadowed` + `shadowed_by_va` to verify `shadowed_by_va` check.
        let _ = t.remove(2);
        assert!(t.by_res.contains_key(&1));
        let mut e3 = mk(va, 5);
        e3.generation = 5;
        t.put_shadowed(3, e3);
        t.shadowed_by_va.insert((va, 3), end);
        t.max_shadowed_size = t.max_shadowed_size.max(end - va);
        assert!(t.has_newer_overlap(1, va, end, 1, 1));
        // Same check with higher generation -> false.
        assert!(!t.has_newer_overlap(1, va, end, 5, 1));
    }

    #[test]
    fn touched_by_into_matches_brute_force_across_boundaries_overlaps_and_sparse_gaps() {
        const PAGE: usize = 0x1000;
        const MIB: usize = 1 << 20;
        let specs: Vec<(usize, usize, usize)> = vec![
            // Packed small textures inside one 1 MiB piece (simulating the 3.5% hit-rate slab)
            (1, 0x10_0000_0000, 0x4000),
            (2, 0x10_0000_4000, 0x4000),
            (3, 0x10_0000_8000, 0x1000),
            (4, 0x10_0000_9000, 0x2000),
            // Exact-range alias
            (5, 0x10_0000_4000, 0x4000),
            // Unaligned sub-page start/end
            (6, 0x10_0002_1800, 0x1000),
            // Texture ending right on a 1 MiB piece boundary, and adjacent texture starting there
            (7, 0x10_000F_E000, 0x2000),
            (8, 0x10_0010_0000, 0x3000),
            // Multi-piece texture spanning 3 pieces (3.5 MiB)
            (9, 0x10_0028_0000, 3 * MIB + 0x8_0000),
            // Distant second region across a huge sparse buffer gap (0x20_0000_0000..0x20_8000_0000)
            (10, 0x30_0000_0000, 0x1_0000),
            (11, 0x30_0004_0000, 0x4000),
        ];
        let mut tbl = Table::new();
        for &(res, src, size) in &specs {
            tbl.link_src_with(res, src, size, false);
        }

        let cases: Vec<(&str, Vec<usize>)> = vec![
            ("empty dirty", vec![]),
            ("all below min_va", vec![0x01_0000_0000, 0x0F_FFFF_F000]),
            ("all above max_end", vec![0x30_0010_0000, 0x40_0000_0000]),
            (
                "sparse-only middle gap (4096 dirty pages, 0 textures)",
                (0..4096).map(|k| 0x20_0000_0000 + k * PAGE).collect(),
            ),
            (
                "adjacent non-overlapping boundaries",
                vec![
                    0x0F_FFFF_F000, // ends right at tex 1 start
                    0x10_0000_B000, // starts right at tex 4 end
                    0x10_0002_0000, // ends at 0x2_1000 < tex 6 start 0x2_1800
                    0x10_0002_3000, // starts > tex 6 end 0x2_2800
                    0x10_000F_D000, // ends right at tex 7 start
                    0x10_0010_3000, // starts right at tex 8 end
                ],
            ),
            (
                "single page hitting exact alias pair + skipping 6 siblings in same 1 MiB piece",
                vec![0x10_0000_5000],
            ),
            (
                "piece-boundary straddling page (unaligned synthetic)",
                vec![0x10_000F_F800],
            ),
            (
                "multi-piece texture hit in two pieces + distant region + sparse gap noise",
                vec![
                    0x10_0002_1000, // overlaps tex 6 [0x2_1800, 0x2_2800)
                    0x10_0030_0000, // inside tex 9 piece 2
                    0x10_0050_0000, // inside tex 9 piece 4
                    0x20_1000_0000, // sparse buffer noise
                    0x20_2000_0000, // sparse buffer noise
                    0x30_0000_F000, // last page of tex 10
                    0x30_0001_0000, // right after tex 10 (miss)
                    0x30_0004_2000, // inside tex 11
                ],
            ),
        ];

        let mut buf = Vec::new();
        for (name, dirty) in cases {
            buf.clear();
            tbl.touched_by_into(&dirty, PAGE, &mut buf);
            buf.sort_unstable();
            buf.dedup();
            let got: BTreeSet<usize> = buf.iter().copied().collect();
            let want = brute_force_matches(&specs, &dirty, PAGE);
            assert_eq!(got, want, "case {name:?} mismatch");
        }

        // Unlinking removes the texture from pre-filtered results while keeping siblings intact.
        tbl.unlink_src(2, 0x10_0000_4000, 0x4000, false);
        assert_eq!(tbl.touched_by(&[0x10_0000_5000]), BTreeSet::from([5]));
    }
}

#[cfg(test)]
mod mirror_gpu_blocks_tests {
    #![cfg(feature = "t-d3d12x-sparse")]
    use super::*;

    fn test_entry(va: usize, src: usize, in_gpu_view: bool, paged: bool, cpu_backed: bool) -> Entry {
        let mut d = [0u8; 0x38];
        d[0..4].copy_from_slice(&3u32.to_le_bytes());
        d[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
        d[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
        d[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
        d[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
        d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
        d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
        Entry {
            device: 0,
            committed_bytes: 0,
            committed_reason: CommittedReason::None,
            va,
            src,
            in_gpu_view,
            in_view: false,
            paged,
            tex: Arc::new(xg::Texture::new(&d).unwrap()),
            states: Vec::new(),
            pending: false,
            gpu_written: false,
            written_call: 0,
            gpu_writers: Vec::new(),
            cpu_backed,
            placed: true,
            unmapped: false,
            generation: 0,
            known: Default::default(),
            target: false,
            dead_ended: false,
            revival_gen: 0,
            revived_while_shadowed: false,
            ever_written: false,
            active_order: 0,
            ever_covered: false,
            revive_track: None,
        }
    }

    #[test]
    fn mirror_gpu_blocks_covers_gpu_views_and_excludes_unrelated_regular_coarse() {
        let mut tbl = Table::new();
        let regular_va = 0x20_0000_0000usize;
        let gpu_va = 0x40_0000_0000usize;
        let cpu_view = 0x30_0000_0000usize;

        let _in_view_false = set_test_in_view_window(false);
        // Regular non-GPU-view CPU texture: stays in `coarse` only, not `mirror_gpu_blocks`.
        tbl.insert(1, test_entry(regular_va, regular_va, false, false, true));
        assert!(tbl.coarse.contains_key(&(regular_va >> SRC_COARSE_SHIFT)));
        assert!(tbl.mirror_gpu_blocks().is_empty());

        // Paired GPU-view texture (`in_gpu_view = true`) with `!paged` (`src = cpu_view`) and
        // `!in_view` must still include `gpu_va >> SRC_COARSE_SHIFT` in `mirror_gpu_blocks`.
        let gen_before = COARSE_GEN.load(Ordering::Acquire);
        tbl.insert(2, test_entry(gpu_va, cpu_view, true, false, true));
        assert!(COARSE_GEN.load(Ordering::Acquire) > gen_before);
        assert_eq!(tbl.mirror_gpu_blocks(), vec![gpu_va >> SRC_COARSE_SHIFT]);

        // Direct `view_coarse` link also merges and deduplicates cleanly.
        let view_va = 0x40_8000_0000usize;
        tbl.link_src_with(3, gpu_va, 0x1_0000, true);
        tbl.link_src_with(4, view_va, 0x1_0000, true);
        assert_eq!(
            tbl.mirror_gpu_blocks(),
            vec![gpu_va >> SRC_COARSE_SHIFT, view_va >> SRC_COARSE_SHIFT]
        );

        let gen_unlink = COARSE_GEN.load(Ordering::Acquire);
        let _ = tbl.remove(2);
        assert!(COARSE_GEN.load(Ordering::Acquire) > gen_unlink);
        assert!(tbl.gpu_view_coarse.is_empty());
        assert_eq!(
            tbl.mirror_gpu_blocks(),
            vec![gpu_va >> SRC_COARSE_SHIFT, view_va >> SRC_COARSE_SHIFT]
        );
        tbl.unlink_src(3, gpu_va, 0x1_0000, true);
        tbl.unlink_src(4, view_va, 0x1_0000, true);
        assert!(tbl.mirror_gpu_blocks().is_empty());
    }

    /// Claude #4165 (c) & #4170 D: verify `dead_candidates` contains ONLY large
    /// (`placed && unmapped`) shadowed entries and matches a full `shadowed.iter()` scan verbatim
    /// on 20,000 shadowed entries (19,950 ended + 50 live), printing `ms/tick` BEFORE vs AFTER;
    /// also verify 34,000 small shadowed entries route through O(delta) `newly_covered_small`.
    #[test]
    fn dead_candidates_matches_full_scan_and_benchmarks_20k_shadowed() {
        let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
        let mut tbl = Table::new();
        let now = std::time::Instant::now();
        const TOTAL: usize = 20_000;
        const LIVE: usize = 50;
        for i in 0..TOTAL {
            let va = 0x50_0000_0000usize + i * 0x1_0000;
            let res_old = 0x1_0000 + i * 2;
            let res_new = 0x1_0001 + i * 2;
            let mut old_e = test_entry(va, va, false, false, true);
            old_e.placed = true;
            old_e.states = vec![D3D12_RESOURCE_STATE_COMMON];
            tbl.insert_at(res_old, old_e, now);
            // Cover with a different VA range so `res_old` goes into `shadowed` with `unmapped=true`.
            let mut new_e = test_entry(va + 0x1000, va + 0x1000, false, false, true);
            new_e.placed = true;
            new_e.states = vec![D3D12_RESOURCE_STATE_COMMON];
            tbl.insert_at(res_new, new_e, now);
            if i < TOTAL - LIVE {
                // Mark ended (matches `note_dead_ended`).
                tbl.dead_candidates.remove(&res_old);
                if let Some(e) = tbl.shadowed.get_mut(&res_old) {
                    e.dead_ended = true;
                }
            }
        }
        assert_eq!(tbl.shadowed.len(), TOTAL);
        assert_eq!(tbl.dead_candidates.len(), LIVE);
        assert!(tbl.newly_covered_small.is_empty());

        let pred = |(&res, e): (&usize, &Entry)| -> Option<(usize, u64, u32, u64)> {
            let state = (e.states.len() == 1).then(|| e.states[0].0 as u32)?;
            let covered = e.placed && e.unmapped;
            let idle = covered && e.cpu_backed && !e.target && state & crate::hle::d3d12x::vram::DEFERRED_WRITE_STATES == 0;
            idle.then_some((res, e.generation, state, e.revival_gen))
        };

        const ROUNDS: usize = 200;
        let t_before = std::time::Instant::now();
        let mut full_hits = Vec::new();
        for _ in 0..ROUNDS {
            full_hits = tbl.shadowed.iter().filter_map(|kv| if kv.1.dead_ended { None } else { pred(kv) }).collect();
        }
        let before_ms = t_before.elapsed().as_secs_f64() * 1000.0 / ROUNDS as f64;

        let t_after = std::time::Instant::now();
        let mut cand_hits = Vec::new();
        for _ in 0..ROUNDS {
            cand_hits = tbl.dead_candidates.iter().filter_map(|&res| tbl.shadowed.get_key_value(&res).and_then(pred)).collect();
        }
        let after_ms = t_after.elapsed().as_secs_f64() * 1000.0 / ROUNDS as f64;

        full_hits.sort_unstable();
        cand_hits.sort_unstable();
        assert_eq!(cand_hits, full_hits);
        assert_eq!(cand_hits.len(), LIVE);

        // Verify 34,000 small shadowed entries NEVER enter `dead_candidates` and drain once via `newly_covered_small`.
        let mut small_tbl = Table::new();
        const SMALL_N: usize = 34_000;
        for i in 0..SMALL_N {
            let va = 0x70_0000_0000usize + i * 0x1_0000;
            let mut old_e = test_entry(va, va, false, false, true);
            old_e.placed = false;
            old_e.states = vec![D3D12_RESOURCE_STATE_COMMON];
            small_tbl.insert_at(0x20_0000 + i * 2, old_e, now);
            let mut new_e = test_entry(va + 0x1000, va + 0x1000, false, false, true);
            new_e.placed = false;
            new_e.states = vec![D3D12_RESOURCE_STATE_COMMON];
            small_tbl.insert_at(0x20_0001 + i * 2, new_e, now);
        }
        assert!(small_tbl.dead_candidates.is_empty(), "small entries must not enter dead_candidates");
        let drained = std::mem::take(&mut small_tbl.newly_covered_small);
        assert_eq!(drained.len(), SMALL_N);
        assert!(small_tbl.newly_covered_small.is_empty(), "second drain must be empty O(delta)");
        println!(
            "[bench-dead-candidates] 20k large shadowed (19950 ended, 50 live): BEFORE full_scan={before_ms:.4} ms/tick, AFTER candidate_set={after_ms:.4} ms/tick ({:.1}x faster); 34k small newly_covered_small drained once={}",
            before_ms / after_ms.max(1e-6),
            drained.len()
        );
    }

    /// Claude #4165 (d): benchmark 16,000 small-texture refresh burst (table lookup & dirty scan).
    #[test]
    fn small_tex_16k_burst_refresh_bench() {
        let mut tbl = Table::new();
        let now = std::time::Instant::now();
        const N: usize = 16_000;
        let t_insert = std::time::Instant::now();
        for i in 0..N {
            let va = 0x60_0000_0000usize + i * 0x1_0000;
            let mut e = test_entry(va, va, false, false, true);
            e.placed = false;
            e.states = vec![D3D12_RESOURCE_STATE_COMMON];
            tbl.insert_at(0x8_0000 + i, e, now);
        }
        let insert_ms = t_insert.elapsed().as_secs_f64() * 1000.0;

        // Steady-state zero dirty pages.
        let t_idle = std::time::Instant::now();
        let mut found = 0usize;
        for _ in 0..50 {
            found += tbl.dead_candidates.len();
        }
        let idle_ms = t_idle.elapsed().as_secs_f64() * 1000.0 / 50.0;

        // Dirty burst touching 128 small textures across scattered pages.
        let mut hits = Vec::new();
        let t_dirty = std::time::Instant::now();
        for r in 0..20 {
            hits.clear();
            let base = 0x60_0000_0000usize + (r * 128) * 0x1_0000;
            for p in 0..128 {
                let addr = base + p * 0x1_0000;
                if let Some(list) = tbl.src_pieces.get(&(addr >> SRC_PIECE_SHIFT)) {
                    for sp in list {
                        if sp.src <= addr && addr < sp.end {
                            hits.push(sp.res);
                        }
                    }
                }
            }
        }
        let dirty_ms = t_dirty.elapsed().as_secs_f64() * 1000.0 / 20.0;
        assert!(found == 0 && !hits.is_empty());
        println!(
            "[bench-16k-burst] insert_16k={insert_ms:.2} ms ({:.4} ms/tex), idle_round={idle_ms:.4} ms, dirty_128_round={dirty_ms:.4} ms",
            insert_ms / N as f64
        );
    }

    #[test]
    fn small_cover_classifies_equal_contains_partial_and_tracks_coverer_written() {
        let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
        assert_eq!(classify_small_cover(0x1000, 0x5000, 0x1000, 0x5000), SmallCoverKind::Equal);
        assert_eq!(classify_small_cover(0x1000, 0x5000, 0x0000, 0x5000), SmallCoverKind::Contains);
        assert_eq!(classify_small_cover(0x1000, 0x5000, 0x1000, 0x6000), SmallCoverKind::Contains);
        assert_eq!(classify_small_cover(0x1000, 0x5000, 0x2000, 0x6000), SmallCoverKind::Partial);
        assert_eq!(classify_small_cover(0x1000, 0x5000, 0x0000, 0x4000), SmallCoverKind::Partial);

        let now = std::time::Instant::now();
        let make_small = |va: usize, w: u64, h: u32| {
            let mut d = [0u8; 0x38];
            d[0..4].copy_from_slice(&3u32.to_le_bytes());
            d[0x10..0x18].copy_from_slice(&w.to_le_bytes());
            d[0x18..0x1C].copy_from_slice(&h.to_le_bytes());
            d[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
            d[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
            d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
            d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
            d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
            let mut e = test_entry(va, va, false, false, true);
            e.placed = false;
            e.tex = Arc::new(xg::Texture::new(&d).unwrap());
            e
        };

        let mut tbl = Table::new();
        // 1. Partial cover, unwritten initially -> written latched -> persists after coverer removed.
        let base_va = 0x80_0000_0000usize;
        tbl.insert_at(1, make_small(base_va, 64, 64), now);
        tbl.insert_at(2, make_small(base_va + 0x1000, 64, 64), now);
        assert_eq!(
            tbl.small_cover_info(1),
            Some(SmallCoverInfo {
                kind: SmallCoverKind::Partial,
                coverer_written: false,
            })
        );
        let cov2_gen = tbl.by_res[&2].generation;
        tbl.note_entry_written(2, cov2_gen);
        assert_eq!(
            tbl.small_cover_info(1),
            Some(SmallCoverInfo {
                kind: SmallCoverKind::Partial,
                coverer_written: true,
            })
        );
        // A later non-covering insert or removing an unrelated entry does not clear latched true.
        // Removing 2 uncovers 1, which cleans up `small_cover_info(1)`.
        let _ = tbl.remove(2);
        assert_eq!(tbl.small_cover_info(1), None);

        // 2. Partial cover upgraded to Contains when a larger placement covers the shadowed entry;
        //    removing a coverer before any write keeps `coverer_written == false`.
        let va2 = 0x81_0000_0000usize;
        tbl.insert_at(10, make_small(va2 + 0x1000, 64, 64), now); // [va2+0x1000, va2+0x5000)
        tbl.insert_at(11, make_small(va2 + 0x2000, 64, 64), now); // partial
        assert_eq!(
            tbl.small_cover_info(10),
            Some(SmallCoverInfo {
                kind: SmallCoverKind::Partial,
                coverer_written: false,
            })
        );
        // Larger coverer [va2, va2+0x10000) contains entry 10.
        tbl.insert_at(12, make_small(va2, 128, 128), now);
        assert_eq!(
            tbl.small_cover_info(10),
            Some(SmallCoverInfo {
                kind: SmallCoverKind::Contains,
                coverer_written: false,
            })
        );
        // Writing an unrelated generation does not latch `coverer_written`.
        let cov12_gen = tbl.by_res[&12].generation;
        tbl.note_entry_written(12, cov12_gen + 99);
        assert_eq!(tbl.small_cover_info(10).unwrap().coverer_written, false);
        // Removing 12 uncovers 11 (newer than 10), so 10 stays shadowed with coverer_written=false.
        let _ = tbl.remove(12);
        assert!(!tbl.coverer_children.contains_key(&(12, cov12_gen)));
        assert_eq!(tbl.small_cover_info(10).unwrap().coverer_written, false);
        assert!(tbl.by_res.contains_key(&11));
        // Removing 11 uncovers 10 and clears its cover info.
        let _ = tbl.remove(11);
        assert_eq!(tbl.small_cover_info(10), None);
        assert!(tbl.by_res.contains_key(&10));
    }
}

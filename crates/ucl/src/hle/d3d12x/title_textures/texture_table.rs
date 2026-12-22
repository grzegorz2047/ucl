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
}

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
    /// Active `(va, PC texture)` → end address (`va + size`); entries with different `(va, end)` are disjoint
    by_va: BTreeMap<(usize, usize), usize>,
    /// Older overlapped textures kept dormant until released or uncovered when a newer one is released
    pub(super) shadowed: BTreeMap<usize, Entry>,
    /// Shadowed `(va, PC texture)` → end address (may overlap)
    shadowed_by_va: BTreeMap<(usize, usize), usize>,
    /// Shadowed entries that previously had active GPU writers (or had a GPU write dropped while
    /// shadowed), so uncovering them counts `unshadowed_with_writers` accurately.
    shadowed_writers: BTreeSet<usize>,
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
            shadowed: BTreeMap::new(),
            shadowed_by_va: BTreeMap::new(),
            shadowed_writers: BTreeSet::new(),
            max_shadowed_size: 0,
            next_generation: 0,
            src_pieces: BTreeMap::new(),
            pending_res: std::collections::BTreeSet::new(),
            coarse: BTreeMap::new(),
            view_coarse: BTreeMap::new(),
            gpu_view_coarse: BTreeMap::new(),
            fallback_uploads: BTreeMap::new(),
        }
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
        self.link_gpu_view_va(&e);
        if let Some(before) = self.by_res.insert(res, e) {
            self.cpu_backed -= usize::from(before.cpu_backed);
            self.unlink_gpu_view_va(&before);
        }
    }

    fn take_active(&mut self, res: usize) -> Option<Entry> {
        let e = self.by_res.remove(&res)?;
        self.cpu_backed -= usize::from(e.cpu_backed);
        self.unlink_gpu_view_va(&e);
        Some(e)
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

    pub(super) fn is_active_pending_remap(&self, res: usize, pgen: u64) -> bool {
        self.pending_remap_gens.get(&res).copied() == Some(pgen)
            && self.by_res.get(&res).is_some_and(|e| e.unmapped)
    }

    fn has_active_overlap(&self, va: usize, end: usize) -> bool {
        if let Some((_, &oend)) = self.by_va.range(..(va, 0)).next_back() {
            if oend > va {
                return true;
            }
        }
        end > va && self.by_va.range((va, 0)..(end, 0)).next().is_some()
    }

    pub(super) fn active_overlaps(&self, va: usize, end: usize) -> Vec<(usize, usize, usize)> {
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
                if let Some(pgen) = self.pending_remap_gens.remove(&ores) {
                    self.stale_pending_remaps.push((ores, pgen));
                }
                self.fallback_uploads.remove(&ores);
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
            if let Some(old) = self.shadowed.remove(&sres) {
                self.refused_remap_counted.remove(&sres);
                self.shadowed_writers.remove(&sres);
                if let Some(pgen) = self.pending_remap_gens.remove(&sres) {
                    self.stale_pending_remaps.push((sres, pgen));
                }
                self.fallback_uploads.remove(&sres);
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
    pub(super) fn insert(&mut self, res: usize, mut entry: Entry) -> (isize, Vec<usize>) {
        self.refused_remap_counted.remove(&res);
        self.shadowed_writers.remove(&res);
        let va = entry.va;
        let end = va.saturating_add(entry.tex.size() as usize);
        let mut pending_delta = 0isize;
        let mut to_unmap = Vec::new();
        if let Some(old) = self.take_active(res) {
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
        if let Some(old) = self.shadowed.remove(&res) {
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
                if old.placed && !old.unmapped && (ova != va || oend != end) {
                    old.unmapped = true;
                    to_unmap.push(ores);
                }
                if old.placed && entry.placed {
                    texture_upload::inherit(&entry.known, &old.known);
                }
                self.max_shadowed_size = self.max_shadowed_size.max(oend.saturating_sub(ova));
                self.shadowed_by_va.insert((ova, ores), oend);
                self.shadowed.insert(ores, old);
            }
        }
        // Also release tiles of any already-shadowed exact-range sibling now overwritten by a
        // different range (e.g. A and B shared an unaligned range, then C overwrites both).
        for (sva, sres, send) in self.shadowed_overlaps(va, end) {
            if sva != va || send != end {
                if let Some(old) = self.shadowed.get_mut(&sres) {
                    if old.placed && !old.unmapped {
                        old.unmapped = true;
                        to_unmap.push(sres);
                    }
                }
            }
        }
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        entry.generation = self.next_generation;
        if entry.pending {
            pending_delta += 1;
            self.pending_res.insert(res);
        }
        self.by_va.insert((va, res), end);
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
        let was_pending = self.pending_remap_gens.remove(&res).is_some();
        if let Some(old) = self.shadowed.remove(&res) {
            self.fallback_uploads.remove(&res);
            self.shadowed_by_va.remove(&(old.va, res));
            if self.shadowed.is_empty() {
                self.max_shadowed_size = 0;
            }
            let st = (old.states.len() == 1).then(|| old.states[0]);
            return (true, was_pending, 0, Vec::new(), st);
        }
        let Some(old) = self.take_active(res) else { return (false, was_pending, 0, Vec::new(), None) };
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
            .filter_map(|(sva, sres, send)| self.shadowed.get(&sres).map(|e| (e.generation, sres, sva, send)))
            .collect();
        cands.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let mut to_remap = Vec::new();
        for (_, sres, sva, send) in cands {
            if self.has_active_overlap(sva, send) {
                continue;
            }
            self.shadowed_by_va.remove(&(sva, sres));
            if let Some(mut e) = self.shadowed.remove(&sres) {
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
}

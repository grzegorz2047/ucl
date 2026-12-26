//! Sparse commit/decommit lifecycle, source holes, early commits, physical tile homes/aliasing, texture demotion, and page protection.

use super::*;

/// The hole masks (`query_tile_holes`) of the 64 KiB tiles `tiles` of the title's CPU memory, in
/// their order. A page in the working set is committed: one query asks that of all their pages.
/// The others go to VirtualQuery, once for each region it reports: it walks a region to its end,
/// so a call a tile over a long committed range grew with the square of the range.
pub(super) unsafe fn source_holes(tiles: &[usize]) -> Vec<u16> {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    /// tiles a working-set query asks for
    const BATCH: usize = 256;
    let mut out = Vec::with_capacity(tiles.len());
    let mut ws: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = Vec::with_capacity(BATCH.min(tiles.len()) * PAGES_PER_TILE);
    // the region the last VirtualQuery reported: [start, end), and whether its pages are accessible
    let mut region = (0usize, 0usize, false);
    for batch in tiles.chunks(BATCH) {
        ws.clear();
        for &t in batch {
            for i in 0..PAGES_PER_TILE {
                ws.push(PSAPI_WORKING_SET_EX_INFORMATION { VirtualAddress: (t + i * PAGE) as *mut c_void, ..std::mem::zeroed() });
            }
        }
        let asked = K32QueryWorkingSetEx(GetCurrentProcess(), ws.as_mut_ptr() as *mut c_void, std::mem::size_of_val(&ws[..]) as u32) != 0;
        for (j, &t) in batch.iter().enumerate() {
            let mut holes = 0xFFFFu16;
            for i in 0..PAGES_PER_TILE {
                let pg = t + i * PAGE;
                // PSAPI_WORKING_SET_EX_BLOCK: bit 0 Valid, bits 4-14 Win32Protection
                let flags = ws[j * PAGES_PER_TILE + i].VirtualAttributes.Flags;
                let protect = ((flags >> 4) & 0x7FF) as u32;
                let mut accessible = asked && flags & 1 != 0 && protect != 0 && protect & (PAGE_NOACCESS | PAGE_GUARD) == 0;
                if !accessible {
                    if !(region.0..region.1).contains(&pg) {
                        #[cfg(test)]
                        tests::VIRTUAL_QUERIES.with(|n| n.set(n.get() + 1));
                        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                        region = if VirtualQuery(pg as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0 || mbi.RegionSize == 0 {
                            (pg, pg + PAGE, false)
                        } else {
                            let ok = mbi.State == MEM_COMMIT && mbi.Protect != 0 && (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) == 0;
                            (pg, (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize).max(pg + PAGE), ok)
                        };
                    }
                    accessible = region.2;
                }
                if accessible {
                    holes &= !(1u16 << i);
                }
            }
            out.push(holes);
        }
    }
    out
}

/// Query actual OS page commitment across the 64 KiB tile at `tile`.
/// Bit `i` in the returned mask is set whenever 4 KiB page `tile + i * PAGE` is not committed
/// and accessible (`MEM_RESERVE`, `MEM_FREE`, `PAGE_NOACCESS`, `PAGE_GUARD`, etc.).
pub(super) unsafe fn query_tile_holes(tile: usize) -> u16 {
    // (a tile of memory committed on first use and still not, `kernelx::lazy`: reserved to the OS,
    // committed zeros to the title – no holes, or its CPU writes would never go up)
    if crate::hle::kernelx::lazy::sparse_is_marked(tile) {
        return 0;
    }
    let mut holes = 0xFFFFu16;
    let end = tile.saturating_add(TILE);
    let mut cur = tile;
    while cur < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        // SAFETY: `VirtualQuery` inspects process virtual memory metadata without dereferencing `cur`.
        let n = VirtualQuery(cur as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>());
        if n == 0 || mbi.RegionSize == 0 {
            break;
        }
        let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize).min(end);
        let accessible = mbi.State == MEM_COMMIT && mbi.Protect != 0 && (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) == 0;
        if accessible {
            let mut pg = cur;
            while pg < region_end {
                holes &= !(1u16 << ((pg - tile) / PAGE));
                pg += PAGE;
            }
        }
        if region_end <= cur {
            break;
        }
        cur = region_end;
    }
    holes
}

/// Update `mapped`, `free`, and `to_zero` for a decommit of `[a, a + n)`.
/// Returns the base addresses of tiles that became completely uncommitted (`holes == 0xFFFF`)
/// and were removed from `mapped` (ready to be unmapped from their sparse window buffers).
pub(super) fn decommit_tiles(
    mapped: &mut FxHashMap<usize, TileEntry>,
    pinned: &FxHashMap<(u32, u32), u32>,
    free: &mut Vec<(u32, u32)>,
    to_zero: &mut BTreeSet<(usize, usize)>,
    a: usize,
    n: usize,
) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    let mut unmapped: Vec<usize> = Vec::new();
    let mut pg = a & !(PAGE - 1);
    let end = a.saturating_add(n);
    while pg < end {
        let t = pg & !(TILE - 1);
        let tile_end = t.saturating_add(TILE).min(end);
        if let Some(entry) = mapped.get_mut(&t) {
            let mut newly_holed = 0u16;
            let mut cleared_sent = false;
            let mut p = pg;
            while p < tile_end {
                let idx = (p - t) / PAGE;
                if entry.sent[idx].take().is_some() {
                    cleared_sent = true;
                }
                let bit = 1u16 << idx;
                if entry.holes & bit == 0 {
                    entry.holes |= bit;
                    newly_holed |= bit;
                }
                p += PAGE;
            }
            if newly_holed != 0 || cleared_sent {
                entry.bump_sent_rev();
            }
            if newly_holed != 0 && entry.src != 0 {
                entry.gen = next_gen();
            }
            if entry.holes == 0xFFFF {
                unmapped.push(t);
            } else if newly_holed != 0 {
                for idx in 0..PAGES_PER_TILE {
                    if newly_holed & (1u16 << idx) != 0 {
                        to_zero.insert((t + idx * PAGE, PAGE));
                    }
                }
            }
        }
        if tile_end <= pg {
            break;
        }
        pg = tile_end;
    }
    for &t in &unmapped {
        if let Some(entry) = mapped.remove(&t) {
            if entry.pool != LAZY && !pinned.contains_key(&entry.pool) {
                free.push(entry.pool);
            }
        }
    }
    // (their pieces only: going over all of them for each page decommitted while a title loads,
    // with no submit to clear them, grew with the square of the pages)
    for &t in &unmapped {
        while let Some(&piece) = to_zero.range((t, 0)..(t + TILE, 0)).next() {
            to_zero.remove(&piece);
        }
    }
    unmapped
}

/// The pieces to clear (`State::to_zero`) as runs: neighbours and pieces inside another together.
pub(super) fn zero_runs(pieces: BTreeSet<(usize, usize)>) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (a, n) in pieces {
        match out.last_mut() {
            Some(l) if a <= l.0 + l.1 => l.1 = l.1.max(a + n - l.0),
            _ => out.push((a, n)),
        }
    }
    out
}

/// commits before the device existed: the pages committed, as disjoint page ranges (start →
/// end) merged with their neighbours, so a commit or decommit costs O(log n) and not a scan of
/// every page committed so far. Like `committed` / `decommitted` with a state, a range counts
/// every page it touches; `init` commits them once the windows exist.
pub(super) static EARLY: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());
/// Before the sparse device exists: pages the title protected other than writable. Commits clear
/// these ranges, and `init` replays what remains after the early commits.
pub(super) static EARLY_NOT_RW: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

pub(super) fn early_protection(early: &mut BTreeMap<usize, usize>, a: usize, n: usize, writable: bool) {
    let (start, end) = page_span(a, n);
    if writable {
        early_remove(early, start, end);
    } else {
        early_add(early, start, end);
    }
}

/// The pages `[a, a + n)` touches, as `[start, end)`.
pub(super) fn page_span(a: usize, n: usize) -> (usize, usize) {
    (a & !(PAGE - 1), a.saturating_add(n).saturating_add(PAGE - 1) & !(PAGE - 1))
}

/// Add the pages `[a, b)` to `early` (ranges as start -> end), merged with the ranges they overlap
/// or touch.
pub(super) fn early_add(early: &mut BTreeMap<usize, usize>, mut a: usize, mut b: usize) {
    if a >= b {
        return;
    }
    if let Some((&s, &e)) = early.range(..=a).next_back() {
        if e >= a {
            a = s;
            b = b.max(e);
            early.remove(&s);
        }
    }
    loop {
        let Some((s, e)) = early.range(a..=b).next().map(|(&s, &e)| (s, e)) else { break };
        b = b.max(e);
        early.remove(&s);
    }
    early.insert(a, b);
}

/// Take the pages `[a, b)` out of `early`; a range that overlaps it keeps the rest.
pub(super) fn early_remove(early: &mut BTreeMap<usize, usize>, a: usize, b: usize) {
    if a >= b {
        return;
    }
    if let Some((&s, &e)) = early.range(..a).next_back() {
        if e > a {
            early.insert(s, a);
            if e > b {
                early.insert(b, e);
                return;
            }
        }
    }
    loop {
        let Some((s, e)) = early.range(a..b).next().map(|(&s, &e)| (s, e)) else { break };
        early.remove(&s);
        if e > b {
            early.insert(b, e);
            break;
        }
    }
}

/// The title committed `[a, a + n)` in a sparse window. The pages of tiles mapped for it that
/// lie outside the range are not committed (holes); the range's pages are.
pub unsafe fn committed(a: usize, n: usize) {
    committed_with_protection(a, n, true);
}

/// `committed`, recording the protection established by the same successful commit without an
/// interval in which an affirmative writability query can observe the new page incorrectly.
pub unsafe fn committed_with_protection(a: usize, n: usize, writable: bool) {
    if n == 0 {
        return;
    }
    super::super::title_textures::mark_hot(a, n);
    ensure_windows_in_range(a, n);
    let pending_prio = {
        let mut g = lock_in_turn(&STATE, &SUBMITS_WAITING);
        let _held = holding(Holder::Commits);
        forget_released(&mut g);
        let Some(s) = g.as_mut() else {
            let (start, end) = page_span(a, n);
            early_add(&mut EARLY.lock().unwrap(), start, end);
            if writable {
                early_remove(&mut EARLY_NOT_RW.lock().unwrap(), start, end);
            } else {
                early_add(&mut EARLY_NOT_RW.lock().unwrap(), start, end);
            }
            return;
        };
        s.commit_range_with_protection(a, n, writable);
        s.take_pending_priority_heaps()
    };
    apply_pending_priorities(pending_prio);
}

/// Whether `tile` currently has at least one aliased VA holder other than `va`.
pub(super) fn alias_has_other_holder(aliased: &FxHashMap<(u32, u32), FxHashSet<usize>>, va: usize, tile: (u32, u32)) -> bool {
    aliased.get(&tile).is_some_and(|holders| holders.iter().any(|&v| v != va))
}

/// Remove `va` as an alias holder of `tile`. Returns `true` when `tile` has no remaining alias
/// holders (or was never aliased) and may be quarantined/freed if unpinned.
pub(super) fn alias_remove_holder(aliased: &mut FxHashMap<(u32, u32), FxHashSet<usize>>, va: usize, tile: (u32, u32)) -> bool {
    let Some(holders) = aliased.get_mut(&tile) else {
        return true;
    };
    holders.remove(&va);
    if holders.is_empty() {
        aliased.remove(&tile);
        true
    } else {
        false
    }
}

/// Fast-path hint set once any pinned sparse tile has been indexed by its physical-page home so
/// callers can skip locking `STATE` when no physical-home tile aliases exist.
static HAS_PHYS_HOME_TILES: AtomicBool = AtomicBool::new(false);

/// Batch-index physical-home aliases (`aliases`: `(home_i, old_at)`) and commit `[home, home + len)`
/// under a single `STATE` lock acquisition.
pub unsafe fn alias_physical_tiles_and_commit(home: usize, len: usize, aliases: &[(usize, Option<usize>)]) {
    if len == 0 && aliases.is_empty() {
        return;
    }
    if len > 0 {
        super::super::title_textures::mark_hot(home, len);
        ensure_windows_in_range(home, len);
    }
    for &(home_i, _) in aliases {
        if len == 0 || home_i < home || home_i >= home.saturating_add(len) {
            super::super::title_textures::mark_hot(home_i, TILE);
            ensure_windows_in_range(home_i, TILE);
        }
    }
    let mut reused_count = 0u64;
    let pending_prio = {
        let mut g = lock_in_turn(&STATE, &SUBMITS_WAITING);
        let _held = holding(Holder::Commits);
        forget_released(&mut g);
        let Some(s) = g.as_mut() else {
            if len > 0 {
                let (start, end) = page_span(home, len);
                early_add(&mut EARLY.lock().unwrap(), start, end);
                early_remove(&mut EARLY_NOT_RW.lock().unwrap(), start, end);
            }
            return;
        };
        let u = crate::gpu::uma::get();
        for &(home_i, old_at) in aliases {
            if (old_at.is_some() || (home_i != 0 && HAS_PHYS_HOME_TILES.load(Ordering::Acquire)))
                && home_i.is_multiple_of(TILE)
                && u.is_some_and(|u| u.is_sparse(home_i))
                && s.alias_physical_tile(old_at, home_i, home_i)
            {
                reused_count += 1;
            }
        }
        if len > 0 {
            s.commit_range_with_protection(home, len, true);
        }
        s.take_pending_priority_heaps()
    };
    if reused_count > 0 {
        record_alias_tile_reused(reused_count);
    }
    apply_pending_priorities(pending_prio);
}

#[inline]
fn record_alias_tile_reused(count: u64) {
    static REUSED: AtomicU64 = AtomicU64::new(0);
    let prev = REUSED.fetch_add(count, Ordering::Relaxed);
    let next = prev + count;
    let mut p2 = (prev.max(15)).next_power_of_two();
    if prev < 16 {
        p2 = 16;
    } else if p2 == prev {
        p2 <<= 1;
    }
    if next >= p2 {
        crate::xlog_info!(
            "sparse windows: physical-page aliasing reused {next} tiles ({} MB) instead of duplicating pinned tiles",
            (next as usize * TILE) >> 20,
        );
    }
}

/// Coalesce 64 KiB tile addresses into sorted, deduplicated contiguous `(start, len)` runs.
fn coalesce_tile_runs(pages: &[usize]) -> Vec<(usize, usize)> {
    if pages.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<usize> = pages.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < sorted.len() {
        let start = sorted[i];
        let mut end = start.saturating_add(TILE);
        i += 1;
        while i < sorted.len() && sorted[i] == end {
            end = end.saturating_add(TILE);
            i += 1;
        }
        runs.push((start, end - start));
    }
    runs
}

/// Chronologically ordered sparse operation batched across a single `MapTitlePhysicalPages` /
/// `XMemMapPhysicalPagesScatter` call.
#[derive(Clone, Copy, Debug)]
pub enum DeferredSparseOp {
    Commit(usize),
    Alias { old: Option<usize>, home: usize, at: usize },
}

/// Apply batched sparse commits and physical-tile aliases in arrival order under a single `STATE`
/// lock acquisition.
///
/// **Batch-independence contract:** callers (such as `kernelx::page_map::DeferredSparseOps`) must
/// split/flush the batch before pushing any operation whose `at`, `old`, or `home` overlaps a VA
/// already touched in the same batch. Within an independent batch, contiguous non-aliased commits
/// are coalesced, while any pending commit over a `parked`/`kept` tile flushes before a subsequent
/// `Alias` so cross-VA reuse clears stale `phys_home_tile` entries before a later page in the same
/// scatter can alias that pinned tile. `on_alias(idx, aliased)` reports the alias attempt outcome
/// at step `idx` (before any trailing commit flush).
pub unsafe fn apply_deferred_ops(ops: &[DeferredSparseOp], mut on_alias: impl FnMut(usize, bool)) {
    if ops.is_empty() {
        return;
    }
    let all_ats: Vec<usize> = ops
        .iter()
        .map(|&op| match op {
            DeferredSparseOp::Commit(at) | DeferredSparseOp::Alias { at, .. } => at,
        })
        .collect();
    let pre_runs = coalesce_tile_runs(&all_ats);
    for &(start, len) in &pre_runs {
        super::super::title_textures::mark_hot(start, len);
        ensure_windows_in_range(start, len);
    }
    let mut reused_count = 0u64;
    let pending_prio = {
        let mut g = lock_in_turn(&STATE, &SUBMITS_WAITING);
        let _held = holding(Holder::Commits);
        forget_released(&mut g);
        let Some(s) = g.as_mut() else {
            for (idx, &op) in ops.iter().enumerate() {
                if matches!(op, DeferredSparseOp::Alias { .. }) {
                    on_alias(idx, false);
                }
            }
            for &(start, len) in &pre_runs {
                let (s0, e0) = page_span(start, len);
                early_add(&mut EARLY.lock().unwrap(), s0, e0);
                early_remove(&mut EARLY_NOT_RW.lock().unwrap(), s0, e0);
            }
            return;
        };
        let u = crate::gpu::uma::get();
        let mut pending_commits: Vec<usize> = Vec::new();
        let mut pending_has_reusable = false;
        let flush_pending = |s: &mut State, pending: &mut Vec<usize>, has_reusable: &mut bool| {
            if pending.is_empty() {
                return;
            }
            for (start, len) in coalesce_tile_runs(pending) {
                s.commit_range_with_protection(start, len, true);
            }
            pending.clear();
            *has_reusable = false;
        };
        for (idx, &op) in ops.iter().enumerate() {
            match op {
                DeferredSparseOp::Commit(at) => {
                    pending_commits.push(at);
                    if !pending_has_reusable && (s.parked.contains_key(&at) || s.kept.contains_key(&at)) {
                        pending_has_reusable = true;
                    }
                }
                DeferredSparseOp::Alias { old, home, at } => {
                    if pending_has_reusable {
                        flush_pending(s, &mut pending_commits, &mut pending_has_reusable);
                    }
                    let aliased = at.is_multiple_of(TILE)
                        && (old.is_some() || (home != 0 && HAS_PHYS_HOME_TILES.load(Ordering::Acquire)))
                        && u.is_some_and(|u| u.is_sparse(at))
                        && s.alias_physical_tile(old, home, at);
                    on_alias(idx, aliased);
                    if aliased {
                        reused_count += 1;
                    } else {
                        pending_commits.push(at);
                        if !pending_has_reusable && (s.parked.contains_key(&at) || s.kept.contains_key(&at)) {
                            pending_has_reusable = true;
                        }
                    }
                }
            }
        }
        flush_pending(s, &mut pending_commits, &mut pending_has_reusable);
        s.take_pending_priority_heaps()
    };
    if reused_count > 0 {
        record_alias_tile_reused(reused_count);
    }
    apply_pending_priorities(pending_prio);
}

/// Try to map sparse window tile `at` onto an existing pinned pool tile belonging to the same
/// physical page (via its previous VA `old` or its physical home `home`), avoiding allocating a
/// duplicate 64 KiB pool tile when `MapTitlePhysicalPages` moves a page away from a placed buffer.
/// Returns `true` if `at` was mapped onto the existing tile, or `false` if the caller should run
/// normal `committed(at, TILE)`.
pub unsafe fn alias_physical_tile(old: Option<usize>, home: usize, at: usize) -> bool {
    if !at.is_multiple_of(TILE) {
        return false;
    }
    if old.is_none() && (home == 0 || !HAS_PHYS_HOME_TILES.load(Ordering::Acquire)) {
        return false;
    }
    if !crate::gpu::uma::get().is_some_and(|u| u.is_sparse(at)) {
        return false;
    }
    super::super::title_textures::mark_hot(at, TILE);
    ensure_windows_in_range(at, TILE);
    let aliased = {
        let mut g = lock_in_turn(&STATE, &SUBMITS_WAITING);
        let _held = holding(Holder::Commits);
        forget_released(&mut g);
        let Some(s) = g.as_mut() else {
            return false;
        };
        s.alias_physical_tile(old, home, at)
    };
    if aliased {
        record_alias_tile_reused(1);
    }
    aliased
}

/// Remove any physical-page home index entries in `[home, home + bytes)` when `FreeTitlePhysicalPages`
/// releases a physical page block, preventing stale matches if the home address is reused later.
pub unsafe fn forget_physical_homes(home: usize, bytes: usize) {
    if bytes == 0 || !HAS_PHYS_HOME_TILES.load(Ordering::Acquire) {
        return;
    }
    let mut g = lock_in_turn(&STATE, &SUBMITS_WAITING);
    let _held = holding(Holder::Other);
    forget_released(&mut g);
    if let Some(s) = g.as_mut() {
        s.forget_physical_homes(home, bytes);
    }
}

/// The title decommitted `[a, a + n)`: tiles whose pages are all uncommitted (whether in one
/// full-tile decommit or incrementally via sub-tile decommits) give their video memory back
/// (unless a placed buffer still pins the pool tile).
pub unsafe fn decommitted(a: usize, n: usize) {
    decommitted_with_home(a, n, None);
}

#[cfg(test)]
thread_local! {
    static BEFORE_DECOMMITTED_HOOK: std::cell::RefCell<Option<Box<dyn FnMut(usize, usize)>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_before_decommitted_hook(f: Option<Box<dyn FnMut(usize, usize)>>) {
    BEFORE_DECOMMITTED_HOOK.with(|slot| *slot.borrow_mut() = f);
}

#[cfg(test)]
pub(crate) fn is_tile_committed_for_test(addr: usize) -> bool {
    let tile = addr & !(TILE - 1);
    let g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = g.as_ref() {
        s.mapped.contains_key(&tile)
    } else {
        EARLY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .range(..=tile)
            .next_back()
            .is_some_and(|(_, &end)| end > tile)
    }
}

/// `decommitted`, optionally indexing `a`'s pinned pool tile under physical page home `home`
/// under the same `STATE` lock before decommitting so a later remap of that physical page from
/// `home` still aliases the pinned tile.
pub unsafe fn decommitted_with_home(a: usize, n: usize, home: Option<usize>) {
    if n == 0 {
        return;
    }
    #[cfg(test)]
    BEFORE_DECOMMITTED_HOOK.with(|slot| {
        if let Some(f) = slot.borrow_mut().as_mut() {
            f(a, n);
        }
    });
    let mut g = lock_in_turn(&STATE, &SUBMITS_WAITING);
    let _held = holding(Holder::Commits);
    forget_released(&mut g);
    let Some(s) = g.as_mut() else {
        let (start, end) = page_span(a, n);
        early_remove(&mut EARLY.lock().unwrap(), start, end);
        return;
    };
    if let Some(h) = home.filter(|&h| h != 0 && n == TILE && a.is_multiple_of(TILE)) {
        s.note_physical_home(a, h);
    }
    s.decommit_range(a, n);
}

/// Batch `decommitted_with_home` over `(addr, len, home)` runs under a single `STATE` lock
/// acquisition, flushing parked tiles once the batch completes or crosses `effective_parked_max`.
pub unsafe fn decommitted_ranges_with_homes(runs: &[(usize, usize, Option<usize>)]) {
    let mut any = false;
    for &(a, n, _) in runs {
        if n > 0 {
            any = true;
            let _ = a;
            #[cfg(test)]
            BEFORE_DECOMMITTED_HOOK.with(|slot| {
                if let Some(f) = slot.borrow_mut().as_mut() {
                    f(a, n);
                }
            });
        }
    }
    if !any {
        return;
    }
    let mut g = lock_in_turn(&STATE, &SUBMITS_WAITING);
    let _held = holding(Holder::Commits);
    forget_released(&mut g);
    let Some(s) = g.as_mut() else {
        let mut early = EARLY.lock().unwrap();
        for &(a, n, _) in runs {
            if n > 0 {
                let (start, end) = page_span(a, n);
                early_remove(&mut early, start, end);
            }
        }
        return;
    };
    let local_pressure = super::super::vram::local_pressure_active();
    let parked_limit = effective_parked_max(local_pressure);
    for &(a, n, home) in runs {
        if n == 0 {
            continue;
        }
        if let Some(h) = home.filter(|&h| h != 0 && n == TILE && a.is_multiple_of(TILE)) {
            s.note_physical_home(a, h);
        }
        s.decommit_range_with_flush(a, n, false);
        if s.parked.len() >= parked_limit && s.flush_parked() {
            s.drain_quarantined();
            s.retire_free_pools();
        }
    }
    if s.parked.len() >= parked_limit && s.flush_parked() {
        s.drain_quarantined();
        s.retire_free_pools();
    }
}

/// `decommitted` around the caller's decommit `os` of `[a, a + n)` in a sparse window (its
/// VirtualFree, called with no lock of UCL's held; its result is returned): a CPU view there (a
/// title's reservation of 64 KiB pages that a GPU view shows) has its pages taken as holes by
/// submits until Windows is done, as `source_decommit` does outside the windows. For a release,
/// drop the pair and `forget_mirrors` inside `os`, after the VirtualFree.
pub unsafe fn decommit<R>(a: usize, n: usize, os: impl FnOnce() -> R) -> R {
    if n == 0 {
        return os();
    }
    let (span, _) = freeing_begins(&SOURCES, a, n);
    decommitted(a, n);
    let r = os();
    freeing_ends(&SOURCES, span);
    r
}

/// Tiles wait for their mapping call (`State::pending`; read without the lock).
pub(super) static PENDING: AtomicBool = AtomicBool::new(false);
static PENDING_WAKE: (Mutex<()>, std::sync::Condvar) = (Mutex::new(()), std::sync::Condvar::new());

/// A tile's mapping was put off: sent by the thread started here in 2 ms, unless something sends
/// it before. Work already on the GPU can reach the memory without another submit (it waits for a
/// value the CPU writes).
pub(super) fn pending_soon() {
    if PENDING.swap(true, Ordering::AcqRel) {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("ucl-tile-maps".into()).spawn(|| {
            crate::hle::thread_priority::boost_xcl_frame_thread("ucl-tile-maps");
            loop {
                {
                    let mut g = PENDING_WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
                    while !PENDING.load(Ordering::Acquire) {
                        g = PENDING_WAKE.1.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
                if PENDING.load(Ordering::Acquire) {
                    send_pending();
                }
            }
        });
    });
    drop(PENDING_WAKE.0.lock().unwrap_or_else(|e| e.into_inner()));
    PENDING_WAKE.1.notify_one();
}

/// The mappings put off go to the GPU now: the CPU is about to signal a fence, and work submitted
/// before the title committed the memory may run because of it.
pub fn send_pending() {
    // (a signal under the state's lock must not wait for it; the thread sends them then)
    let t0 = std::time::Instant::now();
    loop {
        // (asked each time: another thread may be sending them, and has sent them when the flag goes)
        if !PENDING.load(Ordering::Acquire) {
            return;
        }
        // (`UCL_SUBMIT_LOCK_FIRST=1`: a submit that waits for the lock in `before_execute` sends
        // them itself, `flush_pending`)
        if submit_lock_first() && FLUSHERS_WAITING.load(Ordering::Acquire) > 0 {
            if t0.elapsed().as_millis() >= 2 {
                return;
            }
            std::thread::yield_now();
            continue;
        }
        match STATE.try_lock() {
            Ok(mut g) => {
                let _held = holding(Holder::TileMaps);
                if let Some(s) = g.as_mut() {
                    unsafe { s.flush_pending() };
                }
                PENDING.store(false, Ordering::Release);
                return;
            }
            Err(std::sync::TryLockError::Poisoned(_)) => return PENDING.store(false, Ordering::Release),
            Err(std::sync::TryLockError::WouldBlock) if t0.elapsed().as_millis() >= 2 => return,
            Err(std::sync::TryLockError::WouldBlock) => std::thread::yield_now(),
        }
    }
}

impl State {
    /// `committed` with the state locked
    pub(super) unsafe fn commit_range(&mut self, a: usize, n: usize) {
        self.commit_range_with_protection(a, n, true);
    }

    /// `committed_with_protection` with the state locked: `writable` false marks the committed
    /// pages read-only (`TileEntry::not_rw`) for `known_writable`
    pub(super) unsafe fn commit_range_with_protection(&mut self, a: usize, n: usize, writable: bool) {
        // a tile over a CPU view committed at its own address: its own memory from here on
        if !self.mirror_src.is_empty() {
            let mut t = a & !(TILE - 1);
            while t < a.saturating_add(n) {
                if self.unlink_mirror(t) {
                    let not_before = self.value + 1;
                    if let Some(e) = self.mapped.get_mut(&t).filter(|e| e.src != 0) {
                        // (what it held was the CPU view's: cleared, and the pages committed here
                        // are no holes below)
                        *e = TileEntry::with_holes(e.pool, 0xFFFF);
                        e.not_before = not_before;
                        self.to_zero.insert((t, TILE));
                        self.mirrored -= 1;
                        early_add(&mut self.runs, t, t + TILE);
                        MAPPED_GEN.fetch_add(1, Ordering::Release);
                    }
                }
                match t.checked_add(TILE) {
                    Some(next) => t = next,
                    None => break,
                }
            }
        }
        // Outside `if !self.mirror_src.is_empty()`: a tile unlinked earlier may still be in
        // `leaving`, and every tile of a commit at `w` becomes own memory (or must read zeros if
        // no pool tile is found).
        if self.page_views.is_some() && n > 0 {
            let mut ws = Vec::new();
            let mut t = a & !(TILE - 1);
            let end = a.saturating_add(n);
            while t < end {
                if self.has_view_or_again(t) {
                    ws.push(t);
                }
                match t.checked_add(TILE) {
                    Some(next) => t = next,
                    None => break,
                }
            }
            if !ws.is_empty() {
                self.no_views_at(&ws);
            }
        }
        if lazy_commits() {
            self.ensure_listed(a, n);
        } else {
            self.ensure_mapped(a, n, |_| (0xFFFF, 0));
        }
        let mut pg = a & !(PAGE - 1);
        let end = a.saturating_add(n);
        while pg < end {
            let t = pg & !(TILE - 1);
            let tile_end = t.saturating_add(TILE).min(end);
            if let Some(entry) = self.mapped.get_mut(&t) {
                let mut holes_cleared = false;
                let mut p = pg;
                while p < tile_end {
                    let bit = 1u16 << ((p - t) / PAGE);
                    if entry.holes & bit != 0 {
                        entry.holes &= !bit;
                        holes_cleared = true;
                    }
                    if writable {
                        entry.not_rw &= !bit;
                    } else {
                        entry.not_rw |= bit;
                    }
                    p += PAGE;
                }
                if holes_cleared {
                    entry.bump_sent_rev();
                }
            }
            if tile_end <= pg {
                break;
            }
            pg = tile_end;
        }
        self.mapping_epoch = self.mapping_epoch.wrapping_add(1);
    }

    /// `decommitted` with the state locked: the tiles that go are parked (`flush_parked` unmaps
    /// them and frees their pool tiles)
    pub(super) unsafe fn decommit_range(&mut self, a: usize, n: usize) {
        self.decommit_range_with_flush(a, n, true);
    }

    pub(super) unsafe fn decommit_range_with_flush(&mut self, a: usize, n: usize, flush: bool) {
        let mut pools: Vec<(usize, (u32, u32))> = Vec::new();
        let end = a.saturating_add(n);
        if super::super::readback_check::enabled() {
            let rq = self.readbacks.lock().unwrap();
            let own = |va: usize| self.mapped.get(&(va & !(TILE - 1))).is_some_and(|e| e.src == 0);
            let copies = rq.rb_jobs.iter().flat_map(|job| &job.copies).map(|&(va, _, len, _, _)| (va, len));
            super::super::readback_check::decommitted(a, end, copies.filter(|&(va, _)| own(va)));
        }
        // tiles over a CPU view go as a whole (their holes are the CPU view's pages, not these)
        if !self.mirror_src.is_empty() {
            let mut t = a & !(TILE - 1);
            while t < end {
                if self.mirror_src.contains_key(&t) {
                    self.drop_mirror(t);
                }
                match t.checked_add(TILE) {
                    Some(next) => t = next,
                    None => break,
                }
            }
            if flush
                && self.parked.len() >= effective_parked_max(super::super::vram::local_pressure_active())
                && self.flush_parked()
            {
                self.retire_free_pools();
            }
        }
        // a CPU view in a window (a title's reservation of 64 KiB pages a GPU view shows): the
        // tiles over it have holes there too (below, only the entries of these addresses get them)
        if !self.src_runs.is_empty() {
            self.source_decommitted_in(a, n);
        }
        let mut t = a & !(TILE - 1);
        while t < end {
            if let Some(e) = self.mapped.get(&t).filter(|e| e.pool != LAZY) {
                pools.push((t, e.pool));
            }
            match t.checked_add(TILE) {
                Some(next) => t = next,
                None => break,
            }
        }
        let tiles = decommit_tiles(&mut self.mapped, &self.pinned, &mut Vec::new(), &mut self.to_zero, a, n);
        self.mapping_epoch = self.mapping_epoch.wrapping_add(1);
        if tiles.is_empty() {
            return;
        }
        for &t in &tiles {
            early_remove(&mut self.runs, t, t + TILE);
            if let Ok(i) = pools.binary_search_by_key(&t, |p| p.0) {
                self.parked.insert(t, pools[i].1);
            } else {
                self.demoted_lazy = self.demoted_lazy.saturating_sub(1);
            }
        }
        MAPPED_GEN.fetch_add(1, Ordering::Release);
        if flush
            && self.parked.len() >= effective_parked_max(super::super::vram::local_pressure_active())
            && self.flush_parked()
        {
            self.drain_quarantined();
            self.retire_free_pools();
        }
    }

    /// Look up the non-lazy, non-shadow, non-mirror pool tile currently attached to sparse VA `va`
    /// in `mapped`, `kept`, or `parked`.
    fn resident_pool_tile_at(&self, va: usize) -> Option<(u32, u32)> {
        self.mapped
            .get(&va)
            .filter(|e| e.src == 0 && e.pool != LAZY && e.pool.0 != SHADOW_POOL)
            .map(|e| e.pool)
            .or_else(|| self.kept.get(&va).copied())
            .or_else(|| self.parked.get(&va).copied())
    }

    pub(super) fn set_tile_phys_home(&mut self, home: usize, tile: (u32, u32), origin_va: usize) {
        if home == 0 {
            return;
        }
        if let Some(prev_home) = self.tile_phys_home.insert(tile, home) {
            if prev_home != home {
                if self.phys_home_tile.get(&prev_home).is_some_and(|&(t, _)| t == tile) {
                    self.phys_home_tile.remove(&prev_home);
                }
            }
        }
        if let Some((prev_tile, _)) = self.phys_home_tile.insert(home, (tile, origin_va)) {
            if prev_tile != tile && self.tile_phys_home.get(&prev_tile) == Some(&home) {
                self.tile_phys_home.remove(&prev_tile);
            }
        }
        HAS_PHYS_HOME_TILES.store(true, Ordering::Release);
    }

    pub(super) fn forget_tile_phys_home(&mut self, tile: (u32, u32)) {
        if let Some(home) = self.tile_phys_home.remove(&tile) {
            if self.phys_home_tile.get(&home).is_some_and(|&(t, _)| t == tile) {
                self.phys_home_tile.remove(&home);
            }
        }
    }

    fn note_physical_home(&mut self, va: usize, home: usize) {
        if home == 0 {
            return;
        }
        let Some(tile) = self.resident_pool_tile_at(va) else { return };
        if self.pinned.contains_key(&tile) {
            self.set_tile_phys_home(home, tile, va);
        }
    }

    fn forget_physical_homes(&mut self, home: usize, bytes: usize) {
        if self.phys_home_tile.is_empty() {
            return;
        }
        let end = home.saturating_add(bytes);
        let mut h = home & !(TILE - 1);
        while h < end {
            if let Some((tile, _)) = self.phys_home_tile.remove(&h) {
                if self.tile_phys_home.get(&tile) == Some(&h) {
                    self.tile_phys_home.remove(&tile);
                }
            }
            match h.checked_add(TILE) {
                Some(next) => h = next,
                None => break,
            }
        }
    }

    /// Map sparse window tile `at` onto an existing pinned pool tile belonging to the same
    /// physical page (`old` or `home`). Returns `true` on reuse.
    pub(super) unsafe fn alias_physical_tile(&mut self, old: Option<usize>, home: usize, at: usize) -> bool {
        if self.window_index(at).is_none()
            || self.mapped.contains_key(&at)
            || self.mirror_src.contains_key(&at)
            || self.has_view_or_again(at)
            || !self.tile_open(at)
        {
            return false;
        }
        let from_old = old.and_then(|o| {
            self.resident_pool_tile_at(o)
                .filter(|tile| self.pinned.contains_key(tile))
                .map(|tile| (tile, o))
        });
        let found = from_old.or_else(|| {
            if home == 0 {
                return None;
            }
            self.phys_home_tile
                .get(&home)
                .copied()
                .filter(|(tile, _)| self.pinned.contains_key(tile))
        });
        let Some((tile, origin_va)) = found else {
            return false;
        };
        // If `at` already holds a *different* parked/kept tile, fall back to normal `committed`
        // so we do not orphan or clobber that VA's existing mapping.
        let already_mapped_same = self.parked.get(&at) == Some(&tile) || self.kept.get(&at) == Some(&tile);
        if !already_mapped_same && (self.parked.contains_key(&at) || self.kept.contains_key(&at)) {
            return false;
        }
        if already_mapped_same {
            self.parked.remove(&at);
            self.kept.remove(&at);
        }
        let cloned_sent = old
            .and_then(|o| self.mapped.get(&o))
            .filter(|e| e.pool == tile && e.src == 0)
            .map(|e| e.sent.clone());
        let origin_still_holds = self.resident_pool_tile_at(origin_va) == Some(tile);
        let holders = self.aliased_tiles.entry(tile).or_default();
        if origin_still_holds {
            holders.insert(origin_va);
        }
        holders.insert(at);
        if home != 0 {
            self.set_tile_phys_home(home, tile, if origin_still_holds { origin_va } else { at });
        }
        let mut entry = TileEntry::with_holes(tile, 0);
        if !already_mapped_same {
            entry.not_before = self.value + 1;
        }
        if let Some(sent) = cloned_sent {
            entry.sent = sent;
        }
        self.mapped.insert(at, entry);
        early_add(&mut self.runs, at, at + TILE);
        self.mapping_epoch = self.mapping_epoch.wrapping_add(1);
        MAPPED_GEN.fetch_add(1, Ordering::Release);
        if !already_mapped_same {
            self.pending.push(at);
            if self.pending.len() >= PENDING_MAX {
                self.flush_pending();
            } else {
                pending_soon();
            }
        }
        true
    }
}

impl State {
    /// Demote strictly-contained, unpinned, never-CPU-written sparse window tiles covered by a
    /// placed `vram` texture back to `LAZY`, unmapping them onto `NULL` (Tier 2+) or `zero_heap`
    /// (Tier 1) and returning their pool tiles so full 4 MiB sparse pools can retire back to VRAM.
    pub(super) unsafe fn demote_texture_tiles_for(&mut self, va: usize, bytes: usize) -> usize {
        let Some((first, end)) = strict_tile_range(va, bytes) else {
            return 0;
        };
        let mut any = false;
        let mut t = first;
        while t < end {
            if self.mapped.get(&t).is_some_and(|e| {
                e.src == 0
                    && e.pool != LAZY
                    && e.pool.0 != SHADOW_POOL
                    && !self.pinned.contains_key(&e.pool)
                    && !self.aliased_tiles.contains_key(&e.pool)
                    && e.sent.iter().all(|p| p.is_none())
            }) {
                any = true;
                break;
            }
            match t.checked_add(TILE) {
                Some(next) => t = next,
                None => break,
            }
        }
        if !any || !self.ensure_zero_heap() {
            return 0;
        }
        let pending_set: FxHashSet<usize> = if self.pending.is_empty() {
            FxHashSet::default()
        } else {
            self.pending.iter().copied().filter(|&a| a >= first && a < end).collect()
        };
        let mut by_window: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        let mut quarantine_tiles: Vec<(u32, u32)> = Vec::new();
        let mut demoted = 0usize;
        let mut freed_immediate = 0usize;
        let mut t = first;
        while t < end {
            if let Some(wi) = self.window_index(t) {
                let eligible = self.mapped.get(&t).is_some_and(|e| {
                    e.src == 0
                        && e.pool != LAZY
                        && e.pool.0 != SHADOW_POOL
                        && !self.pinned.contains_key(&e.pool)
                        && !self.aliased_tiles.contains_key(&e.pool)
                        && e.sent.iter().all(|p| p.is_none())
                });
                if eligible {
                    let old_tile = {
                        let e = self.mapped.get_mut(&t).unwrap();
                        std::mem::replace(&mut e.pool, LAZY)
                    };
                    self.demoted_lazy += 1;
                    demoted += 1;
                    let stale: Vec<(usize, usize)> = self
                        .to_zero
                        .range((t, 0)..(t.saturating_add(TILE), 0))
                        .copied()
                        .collect();
                    for item in stale {
                        self.to_zero.remove(&item);
                    }
                    by_window.entry(wi).or_default().push(t);
                    if pending_set.contains(&t) {
                        self.free.push(old_tile);
                        freed_immediate += 1;
                    } else {
                        quarantine_tiles.push(old_tile);
                    }
                }
            }
            match t.checked_add(TILE) {
                Some(next) => t = next,
                None => break,
            }
        }
        if demoted == 0 {
            return 0;
        }
        HAS_DEMOTED_LAZY.store(true, Ordering::Release);
        if freed_immediate > 0 {
            self.pending.retain(|a| !pending_set.contains(a) || self.mapped.get(a).is_none_or(|e| e.pool != LAZY));
        }
        let mut unmapped_ws: Vec<usize> = Vec::new();
        for (wi, ts) in by_window {
            let (b, r) = (self.windows[wi].0, self.windows[wi].1.clone());
            TILE_WORK[2].fetch_add(ts.len() as u64, Ordering::Relaxed);
            self.unmap_tiles(&r, b, &ts);
            if self.page_views.is_some() {
                unmapped_ws.extend(ts);
            }
        }
        self.mapping_epoch = self.mapping_epoch.wrapping_add(1);
        let _ = self.signal();
        let val = self.value;
        if let Some(pv) = self.page_views.as_mut() {
            pv.record_called(&unmapped_ws, val);
        }
        if !quarantine_tiles.is_empty() {
            self.quarantine_tiles_with(quarantine_tiles, None, Self::completion_snapshot_try);
            self.drain_quarantined();
        }
        self.retire_free_pools();
        demoted
    }
}

/// Demote strictly-contained, unpinned, never-CPU-written sparse window tiles covered by a
/// placed `vram` texture at `[va, va + bytes)` back to `LAZY`, freeing duplicate VRAM pools.
pub(in crate::hle::d3d12x) unsafe fn demote_texture_tiles(va: usize, bytes: usize) -> usize {
    if !may_demote(bytes) {
        return 0;
    }
    if !super::may_demote_at(va) {
        return 0;
    }
    let mut g = lock_in_turn(&STATE, &SUBMITS_WAITING);
    let _held = holding(Holder::Other);
    forget_released(&mut g);
    let Some(s) = g.as_mut() else {
        return 0;
    };
    let n = s.demote_texture_tiles_for(va, bytes);
    if n > 0 {
        static TOTAL_TILES: AtomicU64 = AtomicU64::new(0);
        static CALLS: AtomicU64 = AtomicU64::new(0);
        let total = TOTAL_TILES.fetch_add(n as u64, Ordering::Relaxed) + n as u64;
        let calls = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        if calls.is_power_of_two() && total >= 64 {
            crate::xlog_info!(
                "sparse windows: demoted {} tiles ({} MB) under {} placed textures ({} LAZY active)",
                total,
                (total * TILE as u64) >> 20,
                calls,
                s.demoted_lazy,
            );
        }
    }
    n
}

/// Whether `[p, p + n)` lies in a sparse window and every page is recorded as committed and
/// writable. False means the caller must ask Windows; this cache only supplies affirmative
/// answers, avoiding `VirtualQuery` walking a multi-gigabyte sparse reservation.
pub fn known_writable(p: usize, n: usize) -> bool {
    let Some(end) = p.checked_add(n) else { return false };
    if n == 0 || !crate::gpu::uma::get().is_some_and(|u| u.is_sparse(p) && u.is_sparse(end - 1)) {
        return false;
    }
    {
        let state = lock_in_turn(&STATE, &SUBMITS_WAITING);
        let _held = holding(Holder::Other);
        let Some(state) = state.as_ref() else { return false };
        if !recorded_committed(&state.mapped, p, end) {
            return false;
        }
    }
    resident_pages_writable(p, end)
}

/// Every page touched by `[p, end)` is recorded (a tile of the window's own, with video memory or
/// `LAZY`), is committed, and has not been given a non-writable protection. A tile over a CPU view
/// (`TileEntry::src`) is never: its own address is no CPU memory (the title reserved it with no
/// access) and its `holes` are the CPU view's pages. Check one 64 KiB tile at a time while
/// holding `STATE`.
pub(super) fn recorded_committed(mapped: &FxHashMap<usize, TileEntry>, p: usize, end: usize) -> bool {
    let mut tile = p & !(TILE - 1);
    while tile < end {
        let first = (p.max(tile) - tile) / PAGE;
        let tile_end = tile.saturating_add(TILE).min(end);
        let last = (tile_end - 1 - tile) / PAGE;
        let pages = last - first + 1;
        let mask = ((((1u32 << pages) - 1) << first) & u16::MAX as u32) as u16;
        if !mapped.get(&tile).is_some_and(|entry| entry.src == 0 && (entry.holes | entry.not_rw) & mask == 0) {
            return false;
        }
        if tile_end <= tile {
            return false;
        }
        tile = tile_end;
    }
    true
}

/// Record a successful protection change in a sparse window. `writable` means a writable
/// protection without PAGE_GUARD. Before device creation, retain page ranges for `init` replay.
pub fn protection_changed(a: usize, n: usize, writable: bool) {
    let Some(end) = a.checked_add(n) else { return };
    let Some(uma) = crate::gpu::uma::get() else { return };
    let mut state = lock_in_turn(&STATE, &SUBMITS_WAITING);
    let _held = holding(Holder::Commits);
    for k in 0..uma.shader_windows() {
        if !uma.is_sparse_window(k) {
            continue;
        }
        let (base, size) = uma.window(k);
        let (start, stop) = (a.max(base), end.min(base.saturating_add(size)));
        if start >= stop {
            continue;
        }
        match state.as_mut() {
            Some(state) => mark_protection(&mut state.mapped, start, stop - start, writable),
            None => early_protection(&mut EARLY_NOT_RW.lock().unwrap(), start, stop - start, writable),
        }
    }
}

pub(super) fn mark_protection(mapped: &mut FxHashMap<usize, TileEntry>, a: usize, n: usize, writable: bool) {
    let end = a.saturating_add(n);
    let mut tile = a & !(TILE - 1);
    while tile < end {
        let first = (a.max(tile) - tile) / PAGE;
        let tile_end = tile.saturating_add(TILE).min(end);
        let last = (tile_end - 1 - tile) / PAGE;
        let pages = last - first + 1;
        let mask = ((((1u32 << pages) - 1) << first) & u16::MAX as u32) as u16;
        if let Some(entry) = mapped.get_mut(&tile) {
            if writable {
                entry.not_rw &= !mask;
            } else {
                entry.not_rw |= mask;
            }
        }
        if tile_end <= tile {
            break;
        }
        tile = tile_end;
    }
}

/// No resident page in `[p, end)` has a non-writable or guard protection. Nonresident pages are
/// judged by the protection record above; this query inspects metadata without touching pages.
pub(super) fn resident_pages_writable(p: usize, end: usize) -> bool {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    const BATCH: usize = 64;
    const WRITABLE: usize = 0x04 | 0x08 | 0x40 | 0x80;
    let (first, last) = (p >> 12, (end - 1) >> 12);
    let mut entries: [PSAPI_WORKING_SET_EX_INFORMATION; BATCH] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let count = (last - page + 1).min(BATCH);
        for (i, entry) in entries[..count].iter_mut().enumerate() {
            *entry = unsafe { std::mem::zeroed() };
            entry.VirtualAddress = ((page + i) << 12) as *mut c_void;
        }
        let bytes = (count * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32;
        if unsafe {
            K32QueryWorkingSetEx(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                entries.as_mut_ptr() as *mut c_void,
                bytes,
            )
        } == 0
        {
            return false;
        }
        if entries[..count].iter().any(|entry| {
            let flags = unsafe { entry.VirtualAttributes.Flags };
            let protection = (flags >> 4) & 0x7FF;
            flags & 1 != 0 && (protection & WRITABLE == 0 || protection & PAGE_GUARD as usize != 0)
        }) {
            return false;
        }
        page += count;
    }
    true
}

//! The pages a texture is read from, and looking again when their mapping changed.
use super::*;

/// The pages of the uploads read through a table: [kept elsewhere, kept at the CPU view's same
/// offset, at that offset never mapped, unmapped] (`kernelx::mirrors::resolve`).
static PAGE_COUNTS: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// What `PAGE_COUNTS` counted so far.
pub fn page_counts() -> [u64; 4] {
    PAGE_COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed))
}

/// The table an upload of the texture at `va` of `size` bytes reads its pages through (None: the
/// title mapped none of them); `count`: its pages go into `PAGE_COUNTS`.
pub(super) fn page_map(va: usize, size: usize, count: bool) -> Option<Arc<texture_upload::PageMap>> {
    let mut at = Vec::new();
    let counts = crate::hle::kernelx::mirrors::resolve(va, size, &mut at)?;
    if count {
        for (c, n) in PAGE_COUNTS.iter().zip(counts) {
            c.fetch_add(n as u64, Ordering::Relaxed);
        }
    }
    Some(Arc::new(texture_upload::PageMap::new(va, at)))
}

/// the changed GPU-view pages of the queue's page mappings a submit takes at most (one upload
/// batch of them); the rest at the next
const CHANGED_MAX: usize = BATCH_BYTES / crate::hle::kernelx::mirrors::PAGE;

/// textures read again for a mapping changed under them
static REREAD: AtomicU64 = AtomicU64::new(0);

/// The textures read again so far because a mapping changed under them.
pub fn rereads() -> u64 {
    REREAD.load(Ordering::Relaxed)
}

/// Physical pages were mapped or unmapped in a GPU view since the last look: textures there
/// whose source changed (a page now mapped under one, or gone from it) read from the new one,
/// uploaded again at this submit. The pages the queue's page mappings changed go up again in
/// the textures read through them (`mapping_changed`).
pub(super) fn recheck_gpu_view_sources() {
    use crate::hle::kernelx::mirrors;
    static SEEN: AtomicU64 = AtomicU64::new(0);
    // (the cursor of the changed pages of the queue's page mappings: one reader, under REFRESH)
    static PAGES_SEEN: AtomicU64 = AtomicU64::new(0);
    let gen = crate::hle::kernelx::gpu_view_map_gen();
    let seen = SEEN.swap(gen, Ordering::AcqRel);
    let (cursor, pages) = mirrors::changes_since(PAGES_SEEN.load(Ordering::Acquire), 0, usize::MAX, CHANGED_MAX);
    PAGES_SEEN.store(cursor, Ordering::Release);
    if seen == gen && pages.is_empty() {
        return;
    }
    let mut changed = false;
    // (the shadowed textures too: one comes back when the texture over it goes)
    let mut g = TEXTURES.lock().unwrap();
    let t = &mut *g;
    // the textures over a changed page: the newest call among their changed pages, and those
    // pages' bytes of them
    let mut remapped: BTreeMap<usize, (u64, Vec<(usize, usize)>)> = BTreeMap::new();
    for &(p, call) in &pages {
        let end = p + mirrors::PAGE;
        for (va, r, to) in t.active_overlaps(p, end).into_iter().chain(t.shadowed_overlaps(p, end)) {
            let e = remapped.entry(r).or_insert((0, Vec::new()));
            e.0 = e.0.max(call);
            e.1.push((p.max(va) - va, end.min(to) - va));
        }
    }
    // the textures whose source may have changed: those overlapping the ranges whose mappings
    // changed since the last look (all of them when the log of changes has lost some)
    let names: Option<std::collections::BTreeSet<usize>> = if seen == gen {
        Some(std::collections::BTreeSet::new())
    } else {
        crate::hle::kernelx::gpu_view_map_changes(seen).map(|ranges| {
            let mut s = std::collections::BTreeSet::new();
            for (lo, hi) in ranges {
                s.extend(t.active_overlaps(lo, hi).into_iter().map(|(_, r, _)| r));
                s.extend(t.shadowed_overlaps(lo, hi).into_iter().map(|(_, r, _)| r));
            }
            s
        })
    }
    .map(|mut s| {
        s.extend(remapped.keys().copied());
        s
    });
    let mut moved: Vec<(usize, usize, usize, usize, bool, bool)> = Vec::new();
    let mut again: Vec<usize> = Vec::new();
    let Table { by_res, shadowed, .. } = t;
    let mut added = 0;
    let mut look = |res: usize, e: &mut Entry, active: bool| {
        let (old, old_in_view, size) = (e.src, e.in_view, e.tex.size() as usize);
        let l = look_again(e, remapped.remove(&res), active);
        if l.moved {
            changed = true;
            if active && e.cpu_backed {
                moved.push((res, old, e.src, size, old_in_view, e.pending));
            }
        }
        if l.again {
            again.push(res);
        }
        added += l.added;
    };
    match &names {
        Some(s) => {
            for &r in s {
                if let Some(e) = by_res.get_mut(&r) {
                    look(r, e, true);
                } else if let Some(e) = shadowed.get_mut(&r) {
                    look(r, e, false);
                }
            }
        }
        None => {
            for (&r, e) in by_res.iter_mut() {
                look(r, e, true);
            }
            for (&r, e) in shadowed.iter_mut() {
                look(r, e, false);
            }
        }
    }
    for (res, old, new, size, old_in_view, pending) in moved {
        t.unlink_src(res, old, size, old_in_view);
        let new_in_view = t.link_src(res, new, size);
        if let Some(e) = t.by_res.get_mut(&res) {
            e.in_view = new_in_view;
        }
        if pending {
            t.pending_res.insert(res);
        }
    }
    adjust_pending(added);
    drop(g);
    if !again.is_empty() {
        AGAIN.lock().unwrap().extend(again);
    }
    if changed {
        TEXTURES_GEN.fetch_add(1, Ordering::Release);
    }
}

/// What a look at a texture after a change of mappings found (`look_again`).
pub(super) struct Looked {
    /// its source is another one
    pub(super) moved: bool,
    /// it goes into AGAIN
    pub(super) again: bool,
    /// to the count of textures to upload (`PENDING`)
    pub(super) added: isize,
}

/// `e` after the mappings changed: its source, and `change`, the newest call among its changed pages
/// with those pages' bytes of it. `PENDING` counts the textures of `by_res` only: a shadowed one (not
/// `active`) is counted once it is uncovered (`Table::remove`). Counted here as well, it stayed in the
/// count for good, and no submit could leave the refresh early any more.
pub(super) fn look_again(e: &mut Entry, change: Option<(u64, Vec<(usize, usize)>)>, active: bool) -> Looked {
    let before = e.pending;
    let moved = recheck_source(e);
    let again = change.is_some_and(|(call, parts)| mapping_changed(e, call, parts, active));
    Looked { moved, again, added: isize::from(active && e.pending && !before) }
}

/// `e` is the title's memory's again, if the GPU wrote it last. Its pages were compared before that:
/// what they held is not what the PC texture holds.
pub(super) fn from_memory_again(e: &mut Entry) {
    if std::mem::take(&mut e.gpu_written) {
        texture_upload::not_known(&e.known, e.src, None);
    }
}

/// The queue's page mappings changed `parts` (from, to) of `e` by call `call`. A texture read
/// through its pages sends them again with its next upload, as known changes with no comparison
/// (a clean pool page newly mapped holds bytes the PC texture never had): true, and it goes into
/// AGAIN. A shadowed one goes up whole once it is uncovered, as on a change of its source. The
/// GPU's write of a list submitted at or after that call stays; an older one gives way.
pub(super) fn mapping_changed(e: &mut Entry, call: u64, parts: Vec<(usize, usize)>, active: bool) -> bool {
    if !e.paged || e.pending || (e.gpu_written && e.written_call >= call) {
        return false;
    }
    from_memory_again(e);
    REREAD.fetch_add(1, Ordering::Relaxed);
    if !active {
        e.pending = true;
        return false;
    }
    texture_upload::stale(&e.known, e.src, parts);
    true
}

/// `e`'s source again (a texture in a GPU view): when it changed, `e` reads the new one and is
/// uploaded at the next submit. Whether it changed.
pub(super) fn recheck_source(e: &mut Entry) -> bool {
    if !e.cpu_backed || !e.in_gpu_view {
        return false;
    }
    let (src, paged) = source_of(e.va, e.tex.size() as usize);
    if src == e.src && paged == e.paged {
        return false;
    }
    if paged && !e.paged {
        note_paged(e.va);
    }
    (e.src, e.paged) = (src, paged);
    e.pending = true;
    true
}

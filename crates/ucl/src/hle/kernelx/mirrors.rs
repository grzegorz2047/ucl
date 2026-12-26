//! GPU views of the title's CPU memory. A retail game reserves 24 GB of 64 KiB pages twice
//! in a row: once readable by the CPU (PAGE_READWRITE), once with PAGE_NOACCESS |
//! PAGE_GRAPHICS_NOACCESS. It maps physical pages only into the first, yet places GPU
//! resources at the same offset in the second (its Bink video planes: the decoder writes the
//! first view, the video shader samples textures in the second). On the console the second
//! reservation is a GPU-only view of the first; here it is separate, empty memory – the
//! video was its colour of zero luma and chroma, a green screen. `source` names the CPU view
//! behind an address of such a GPU view, which `d3d12x::title_textures` reads and watches.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, RwLock};

/// MEM_LARGE_PAGES | MEM_PHYSICAL: the console's 64 KiB pages
const PAGES_64K: u32 = 0x2040_0000;
/// PAGE_GRAPHICS_NOACCESS
const GRAPHICS_NOACCESS: u32 = 0x800;

struct State {
    /// CPU-readable reservations of 64 KiB pages, oldest first: (base, size)
    cpu: Vec<(usize, usize)>,
    /// GPU view base → (size, CPU view base)
    gpu: BTreeMap<usize, (usize, usize)>,
}
static STATE: Mutex<State> = Mutex::new(State { cpu: Vec::new(), gpu: BTreeMap::new() });
/// The pairs in `STATE.gpu`: while there are none no GPU view shows CPU memory, and a
/// decommit asks nothing more (`cpu_view_part`).
static PAIRS: AtomicUsize = AtomicUsize::new(0);

/// Whether `(t, p)` is a CPU-inaccessible GPU-view alias reservation (`MEM_64K_PAGES`
/// reserve with `PAGE_GRAPHICS_NOACCESS | PAGE_NOACCESS`).
pub fn is_gpu_view_reservation(t: u32, p: u32) -> bool {
    t & PAGES_64K == PAGES_64K && t & 0x1000 == 0 && p & GRAPHICS_NOACCESS != 0 && p & 0xFF == super::mem::PAGE_NOACCESS
}

/// The most recent CPU view of `size` bytes without a GPU view yet.
fn unpaired_cpu(s: &State, size: usize) -> Option<usize> {
    let taken: Vec<usize> = s.gpu.values().map(|&(_, c)| c).collect();
    s.cpu.iter().rev().find(|&&(b, n)| n == size && !taken.contains(&b)).map(|&(b, _)| b)
}

/// Whether a GPU-view reservation of `size` bytes made now would be paired (`reserved`): a
/// CPU view of that size waits for its GPU view.
pub fn would_pair(size: usize) -> bool {
    unpaired_cpu(&STATE.lock().unwrap(), size).is_some()
}

/// A reservation of `size` bytes at `base` with allocation type `t` and protection `p`.
/// True: it is a GPU view and was paired with its CPU view.
pub fn reserved(base: usize, size: usize, t: u32, p: u32) -> bool {
    if t & PAGES_64K != PAGES_64K || t & 0x1000 != 0 {
        return false;
    }
    let mut s = STATE.lock().unwrap();
    if p & GRAPHICS_NOACCESS != 0 && p & 0xFF == super::mem::PAGE_NOACCESS {
        if let Some(cpu) = unpaired_cpu(&s, size) {
            if s.gpu.insert(base, (size, cpu)).is_none() {
                PAIRS.fetch_add(1, Ordering::Release);
            }
            drop(s);
            crate::xlog_info!("kernelx: reservation {base:#x} ({size:#x} bytes, no CPU access) is the GPU view of {cpu:#x}");
            // what `source` says for these addresses changed (readers of GPU views look again)
            super::note_gpu_view_change(base, size);
            return true;
        }
    } else if p & 0xFF != super::mem::PAGE_NOACCESS {
        s.cpu.push((base, size));
    }
    false
}

/// The reservation at `base` was released (before its address can be handed out again: a
/// new reservation there would otherwise still be paired). A pair that goes takes the
/// tiles that showed its CPU view with it (`sparse::forget_mirrors`, told with this lock
/// dropped: sparse asks `source` with its own held), and both addresses may be given out anew.
pub fn released(base: usize) {
    let mut s = STATE.lock().unwrap();
    s.cpu.retain(|&(b, _)| b != base);
    // (GPU view, size, CPU view)
    let mut gone: Vec<(usize, usize, usize)> = s.gpu.remove(&base).map(|(n, c)| (base, n, c)).into_iter().collect();
    s.gpu.retain(|&g, &mut (n, c)| {
        if c == base {
            gone.push((g, n, c));
        }
        c != base
    });
    PAIRS.fetch_sub(gone.len(), Ordering::Release);
    // the pages the page-mapping method named in the views that go (with the views' lock held)
    if !gone.is_empty() && MAPPED.load(Ordering::Acquire) != 0 {
        let mut p = write_pages();
        for &(g, n, _) in &gone {
            let named: Vec<usize> = p.shown.range(g..g + n).map(|(&k, _)| k).collect();
            for k in named {
                p.unset(k);
            }
        }
    }
    drop(s);
    for (g, n, c) in gone {
        super::note_gpu_view_change(g, n);
        crate::hle::d3d12x::vram::note_physical_remap_ranges(&[(g, g.saturating_add(n))]);
        for (a, len) in [(g, n), (c, n)] {
            #[cfg(test)]
            super::tests::FORGOTTEN.with(|f| f.borrow_mut().push((a, len)));
            crate::hle::d3d12x::sparse::forget_mirrors(a, len);
        }
    }
}

/// The part of `[a, a + n)` (`n == 0`: from `a` to the end of its reservation) that lies in
/// the CPU view of a pair – memory whose pages tiles of its GPU view may show – as (start,
/// bytes). One atomic load while nothing is paired.
pub fn cpu_view_part(a: usize, n: usize) -> Option<(usize, usize)> {
    if PAIRS.load(Ordering::Acquire) == 0 {
        return None;
    }
    let s = STATE.lock().unwrap();
    s.gpu.values().find_map(|&(size, c)| {
        let end = c + size;
        (a >= c && a < end).then(|| (a, if n == 0 { end - a } else { n.min(end - a) }))
    })
}

/// Whether any paired GPU-view reservation currently exists.
#[inline]
pub fn any_pairs() -> bool {
    PAIRS.load(Ordering::Acquire) != 0
}

fn range_in_pair(va: usize, len: usize) -> bool {
    if PAIRS.load(Ordering::Acquire) == 0 {
        return false;
    }
    let end = va.saturating_add(len.max(1));
    let Ok(s) = STATE.try_lock() else { return true };
    s.gpu.iter().any(|(&gpu, &(size, cpu))| {
        let gpu_end = gpu.saturating_add(size);
        let cpu_end = cpu.saturating_add(size);
        (va < gpu_end && gpu < end) || (va < cpu_end && cpu < end)
    })
}

/// Non-blocking alias predicate for scoped barriers: returns `true` (must fall back to global
/// sync) whenever `[va, va + len)` overlaps either side of a paired mirror reservation OR any
/// mapped mirror page — in either direction (`PAGES.shown` GPU views OR `PAGES.by_at` physical
/// backing pages) — or on lock contention.
pub fn blocks_scoped_barrier(va: usize, len: usize) -> bool {
    if range_in_pair(va, len) {
        return true;
    }
    if MAPPED.load(Ordering::Acquire) == 0 {
        return false;
    }
    let p = match PAGES.try_read() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return true,
    };
    let (first, last) = span(va, len);
    p.shown.range(first..=last).next().is_some()
        || p.by_at.range((first, 0)..=(last, usize::MAX)).next().is_some()
}

/// The CPU-view address behind `va` when `va` lies in a GPU view.
pub fn source(va: usize) -> Option<usize> {
    if PAIRS.load(Ordering::Acquire) == 0 {
        return None;
    }
    let s = STATE.lock().unwrap();
    let (&gpu, &(size, cpu)) = s.gpu.range(..=va).next_back()?;
    (va < gpu + size).then(|| cpu + (va - gpu))
}

/// True only when `[a, a + len)` and `[b, b + len)` are proven to address the exact
/// same backing memory via paired GPU/CPU reservations without remapped pages.
pub fn same_backing(a: usize, b: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    if a == b {
        return true;
    }
    let (Some(a_end), Some(b_end)) = (a.checked_add(len), b.checked_add(len)) else {
        return false;
    };
    if PAIRS.load(Ordering::Acquire) == 0 {
        return false;
    }
    let resolve_pair = |s: &State, va: usize, va_end: usize| {
        let (&base, &(size, cpu)) = s.gpu.range(..=va).next_back()?;
        let base_end = base.checked_add(size)?;
        let cpu_end = cpu.checked_add(size)?;
        let mapped_cpu = cpu.checked_add(va - base)?;
        let mapped_end = mapped_cpu.checked_add(len)?;
        (va_end <= base_end && mapped_end <= cpu_end).then_some((mapped_cpu, mapped_end))
    };
    let Some((cpu, gpu_views)) = ({
        let s = STATE.lock().unwrap();
        match (resolve_pair(&s, a, a_end), resolve_pair(&s, b, b_end)) {
            (Some((ca, _)), Some((cb, _))) if ca == cb => Some((ca, [Some(a), Some(b)])),
            (Some((ca, _)), None) if ca == b => Some((b, [Some(a), None])),
            (None, Some((cb, _))) if cb == a => Some((a, [None, Some(b)])),
            _ => None,
        }
    }) else {
        return false;
    };
    if MAPPED.load(Ordering::Acquire) == 0 {
        return true;
    }
    let cpu_first = cpu & !(PAGE - 1);
    let p = read_pages();
    for gpu in gpu_views.into_iter().flatten() {
        if (gpu & (PAGE - 1)) != (cpu & (PAGE - 1)) {
            return false;
        }
        let (first, last) = span(gpu, len);
        let mut page = first;
        loop {
            if let Some(e) = p.shown.get(&page) {
                if e.at != cpu_first + (page - first) {
                    return false;
                }
            }
            if page == last {
                break;
            }
            page += PAGE;
        }
    }
    true
}

/// All GPU-view addresses paired with `cpu_va` (reverse of `source`).
pub fn gpu_views_of(cpu_va: usize) -> Vec<usize> {
    let s = STATE.lock().unwrap();
    s.gpu
        .iter()
        .filter_map(|(&gpu, &(size, cpu))| (cpu_va >= cpu && cpu_va < cpu + size).then(|| gpu + (cpu_va - cpu)))
        .collect()
}

/// Bytes of a page the queue's page-mapping method maps (the console's 64 KiB pages).
pub const PAGE: usize = 0x1_0000;
/// Shift (`2 MiB`) for coarse write-watch buckets tracking mapped mirror places (matching
/// `title_textures::SRC_COARSE_SHIFT`).
pub const WATCH_BLOCK_SHIFT: usize = 21;
/// Size in bytes (`2 MiB`) of one coarse mirror write-watch block.
pub const WATCH_BLOCK: usize = 1 << WATCH_BLOCK_SHIFT;

/// The mappings of one call of the queue's page-mapping method, `CopyPageMappingsBatchX(count,
/// batches, pool, pool pages, …)` (queue #29; #31 in the newer layout), checked whole: (GPU-view
/// page, the pool page it is given or `None`: unmapped), in the call's order. `count` batches
/// of 24 bytes – the first destination address (u64), the number of ranges (u32), a pointer
/// to them at +16 – each range three u32: the kind (0: `count` pool pages from `start` on,
/// 1: pool page `start` at each of `count` pages, 2: unmapped, 3: left as they are), `start`
/// and `count`. The pool is `pool_pages` pages of `PAGE` at `pool`. `None` when a batch or a
/// range is not readable, a range leaves the pool or has an unknown kind, or the call names
/// over `MOST` pages. No lock.
pub unsafe fn decode_batches(count: u32, batches: usize, pool: usize, pool_pages: u32) -> Option<Vec<(usize, Option<usize>)>> {
    const BATCH: usize = 24;
    const RANGE: usize = 12;
    const MOST: usize = 1 << 20;
    let readable = crate::gpu::shader::readable;
    let n = count as usize;
    if n == 0 {
        return Some(Vec::new());
    }
    if n > MOST || !readable(batches, n * BATCH) {
        return None;
    }
    let mut changes: Vec<(usize, Option<usize>)> = Vec::new();
    for b in 0..n {
        let p = batches + b * BATCH;
        let dest = (p as *const u64).read_unaligned() as usize & !(PAGE - 1);
        let ranges_n = ((p + 8) as *const u32).read_unaligned() as usize;
        let ranges = ((p + 16) as *const usize).read_unaligned();
        if ranges_n == 0 {
            continue;
        }
        if ranges_n > MOST || !readable(ranges, ranges_n * RANGE) {
            return None;
        }
        let mut at = dest;
        for r in 0..ranges_n {
            let q = (ranges + r * RANGE) as *const u32;
            let (kind, start, len) = (q.read_unaligned(), q.add(1).read_unaligned() as usize, q.add(2).read_unaligned() as usize);
            let inside = |k: usize| start.checked_add(k).is_some_and(|e| e <= pool_pages as usize);
            if changes.len() + len > MOST || at.checked_add(len * PAGE).is_none() {
                return None;
            }
            match kind {
                0 if inside(len) => changes.extend((0..len).map(|k| (at + k * PAGE, Some(pool + (start + k) * PAGE)))),
                1 if start < pool_pages as usize => changes.extend((0..len).map(|k| (at + k * PAGE, Some(pool + start * PAGE)))),
                2 => changes.extend((0..len).map(|k| (at + k * PAGE, None))),
                3 => {}
                _ => return None,
            }
            at += len * PAGE;
        }
    }
    Some(changes)
}

/// What a GPU-view page the page-mapping method named shows (`apply_batches`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shown {
    /// the physical page (0: nothing)
    pub page: usize,
    /// where UCL keeps that page's bytes now (0: nothing)
    pub at: usize,
    /// the place is memory whose decommit and release kernelx sees: a tile may show it
    pub tile: bool,
    /// the call (`calls`) that last changed what it shows
    pub call: u64,
    /// its key in `Pages::log`
    pub seq: u64,
}

/// The record of the page-mapping method: the GPU-view pages it named, and what leads to them.
#[derive(Default)]
struct Pages {
    watch_delta: watch_delta::Tracker,
    /// GPU-view page → what it shows
    shown: BTreeMap<usize, Shown>,
    /// physical page → the GPU-view pages that show it
    by_page: HashMap<usize, Vec<usize>>,
    /// (place, GPU-view page); pages with no place are not in it
    by_at: BTreeSet<(usize, usize)>,
    /// 2 MiB block of a place (`place >> WATCH_BLOCK_SHIFT`) → the pages kept in it
    blocks: HashMap<usize, u32>,
    /// `(gpu_view_block, place_page)` pairs → pages mapping between them; tracks when a watched
    /// GPU-view block gains or loses a 64 KiB backing place page even if that page shares a 2 MiB
    /// block with another mapping or was already referenced by another GPU-view block.
    pair_pages: HashMap<(usize, usize), u32>,
    /// seq → GPU-view page: one entry a page, its last change
    log: BTreeMap<u64, usize>,
    seq: u64,
}

impl Pages {
    /// `g` shows `page`, kept at `at`, from `call` on. False, and nothing logged, when it
    /// shows that page at that place already (the title named the mapping it has).
    fn set(&mut self, g: usize, page: usize, at: usize, tile: bool, call: u64) -> bool {
        if self.shown.get(&g).is_some_and(|e| e.page == page && e.at == at) {
            return false;
        }
        let mut gen_changed = self.unlink(g);
        self.seq += 1;
        let seq = self.seq;
        if page != 0 {
            self.by_page.entry(page).or_default().push(g);
        }
        gen_changed |= self.link_at(at, g);
        self.log.insert(seq, g);
        self.shown.insert(g, Shown { page, at, tile, call, seq });
        // Publish `MAPPED` before bumping `SHOWN_GEN` (both Release, paired with Acquire loads in
        // `shown_gen()` and `shown_blocks*()`), so a reader observing a new `mirror_gen` on a
        // 0 -> 1 transition cannot see `MAPPED == 0` and cache an empty `MirrorWatchPart`.
        MAPPED.store(self.shown.len(), Ordering::Release);
        if gen_changed {
            SHOWN_GEN.fetch_add(1, Ordering::Release);
        }
        CHANGE_SEQ.store(seq, Ordering::Release);
        true
    }

    /// `g` leaves the record (its view went).
    fn unset(&mut self, g: usize) {
        let gen_changed = self.unlink(g);
        self.shown.remove(&g);
        MAPPED.store(self.shown.len(), Ordering::Release);
        if gen_changed {
            SHOWN_GEN.fetch_add(1, Ordering::Release);
        }
    }

    /// `g`'s entry out of the indexes and the log (it stays in `shown`). Returns whether place
    /// block or `(gpu_view_block, place_page)` pair membership changed.
    fn unlink(&mut self, g: usize) -> bool {
        let Some(e) = self.shown.get(&g).copied() else { return false };
        if let Some(v) = self.by_page.get_mut(&e.page) {
            v.retain(|&x| x != g);
            if v.is_empty() {
                self.by_page.remove(&e.page);
            }
        }
        let gen_changed = self.unlink_at(e.at, g);
        self.log.remove(&e.seq);
        gen_changed
    }

    /// `g` is kept at `at` (0: nothing) in `by_at`, `blocks`, and `pair_pages`. Returns whether
    /// `blocks` or `pair_pages` gained a new entry so the caller can bump `SHOWN_GEN` after
    /// `self.shown` and `MAPPED` are published.
    fn link_at(&mut self, at: usize, g: usize) -> bool {
        if at == 0 {
            return false;
        }
        self.by_at.insert((at, g));
        self.watch_delta.note(g, at, true);
        let at_blk = at >> WATCH_BLOCK_SHIFT;
        let n = self.blocks.entry(at_blk).or_insert(0);
        *n += 1;
        let mut changed = *n == 1;
        let pn = self.pair_pages.entry((g >> WATCH_BLOCK_SHIFT, at)).or_insert(0);
        *pn += 1;
        if *pn == 1 {
            changed = true;
        }
        changed
    }

    /// `g` is no longer kept at `at` (0: nothing) in `by_at`, `blocks`, and `pair_pages`. Returns
    /// whether `blocks` or `pair_pages` lost its last entry so the caller can bump `SHOWN_GEN`
    /// after `self.shown` and `MAPPED` are updated.
    fn unlink_at(&mut self, at: usize, g: usize) -> bool {
        if at == 0 {
            return false;
        }
        self.by_at.remove(&(at, g));
        self.watch_delta.note(g, at, false);
        let at_blk = at >> WATCH_BLOCK_SHIFT;
        let mut changed = false;
        if let Some(n) = self.blocks.get_mut(&at_blk) {
            *n -= 1;
            if *n == 0 {
                self.blocks.remove(&at_blk);
                changed = true;
            }
        }
        let pair = (g >> WATCH_BLOCK_SHIFT, at);
        if let Some(pn) = self.pair_pages.get_mut(&pair) {
            *pn -= 1;
            if *pn == 0 {
                self.pair_pages.remove(&pair);
                changed = true;
            }
        }
        changed
    }

    /// The page `g` shows is kept at `at` now (0: nowhere), with `tile` for it. A move
    /// keeps its call and its place in the log; `changed` (a call) logs it as a change of
    /// what `g` shows: its bytes appear or go.
    fn place(&mut self, g: usize, at: usize, tile: bool, changed: Option<u64>) {
        let Some(mut e) = self.shown.get(&g).copied() else { return };
        let mut gen_changed = self.unlink_at(e.at, g);
        gen_changed |= self.link_at(at, g);
        (e.at, e.tile) = (at, tile);
        if let Some(call) = changed {
            self.log.remove(&e.seq);
            self.seq += 1;
            (e.seq, e.call) = (self.seq, call);
            self.log.insert(e.seq, g);
            CHANGE_SEQ.store(e.seq, Ordering::Release);
        }
        self.shown.insert(g, e);
        if gen_changed {
            SHOWN_GEN.fetch_add(1, Ordering::Release);
        }
    }
}

/// The record, under a lock of its own: `STATE` → `PAGES` where both are held (`apply_batches`,
/// `released`); every reader takes it alone. Nothing is called with it held.
static PAGES: LazyLock<RwLock<Pages>> = LazyLock::new(Default::default);
/// The pages in the record: while there are none, a reader takes today's path after one
/// atomic load.
static MAPPED: AtomicUsize = AtomicUsize::new(0);
/// The calls of the page-mapping method that were recorded.
static CALLS: AtomicU64 = AtomicU64::new(0);
/// `Pages::seq`: the last change of the record.
static CHANGE_SEQ: AtomicU64 = AtomicU64::new(0);
/// Counts the times a place block or `(gpu_view_block, place_page)` pair came to hold the
/// place of a shown page, or ceased to.
static SHOWN_GEN: AtomicU64 = AtomicU64::new(0);
/// GPU-view pages whose page moved, and whose place followed it (`page_at`).
static MOVED: AtomicU64 = AtomicU64::new(0);

fn read_pages() -> std::sync::RwLockReadGuard<'static, Pages> {
    PAGES.read().unwrap_or_else(|e| e.into_inner())
}

fn write_pages() -> std::sync::RwLockWriteGuard<'static, Pages> {
    PAGES.write().unwrap_or_else(|e| e.into_inner())
}

/// What one `apply_batches` call did, in 64 KiB pages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mapped {
    /// given a pool page with a physical page the title mapped there
    pub mapped: u64,
    /// unmapped
    pub unmapped: u64,
    /// given a pool page with no physical page mapped there (or one with no place): they
    /// show nothing
    pub empty: u64,
    /// outside every GPU view: not recorded
    pub elsewhere: u64,
}

/// One call of the queue's page-mapping method (`decode_batches`): each page of a GPU view it
/// names records the physical page the title had mapped at its pool page then (the console
/// copies the mapping at the call; `Away::title`) and where UCL keeps that page's bytes now.
/// A pool page with no page mapped shows nothing. `None` – nothing recorded – for a call
/// `decode_batches` refuses. AWAY is held from the lookup to the record, so a page that moves
/// in between cannot be recorded at the place it left.
pub unsafe fn apply_batches(count: u32, batches: usize, pool: usize, pool_pages: u32) -> Option<Mapped> {
    let changes = decode_batches(count, batches, pool, pool_pages)?;
    let call = CALLS.fetch_add(1, Ordering::AcqRel) + 1;
    let away = super::AWAY.lock().unwrap();
    // (GPU-view page, None: unmapped, or (physical page, place, tile) with 0 for none)
    let changes: Vec<(usize, Option<(usize, usize, bool)>)> = changes
        .into_iter()
        .map(|(g, to)| {
            let to = to.map(|pool| {
                let page = away.as_ref().and_then(|a| a.title.get(pool)).unwrap_or(0);
                let (at, home) = if page != 0 { super::place_of(away.as_ref(), page) } else { (0, false) };
                (page, at, at != 0 && (home || super::freeing_is_seen(at)))
            });
            (g, to)
        })
        .collect();
    // (the views stay while the record is written)
    let s = STATE.lock().unwrap();
    let in_view = |va: usize| s.gpu.range(..=va).next_back().is_some_and(|(&g, &(size, _))| va < g + size);
    let mut pages = write_pages();
    let mut out = Mapped::default();
    // (the GPU-view pages that show something else now)
    let mut changed: Vec<usize> = Vec::new();
    for (g, to) in changes {
        if !in_view(g) {
            out.elsewhere += 1;
            continue;
        }
        let set = match to {
            None => {
                out.unmapped += 1;
                pages.set(g, 0, 0, false, call)
            }
            Some((page, at, _)) if page == 0 || at == 0 => {
                out.empty += 1;
                pages.set(g, 0, 0, false, call)
            }
            Some((page, at, tile)) => {
                out.mapped += 1;
                pages.set(g, page, at, tile, call)
            }
        };
        if set {
            changed.push(g);
        }
    }
    drop(pages);
    drop(s);
    // (the tiles over them are linked again at the next submit)
    crate::hle::d3d12x::sparse::remapped(&changed);
    crate::hle::d3d12x::vram::note_physical_remap_pages(&changed);
    drop(away);
    Some(out)
}

/// What an address shows to the GPU (`shows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shows {
    /// not in a GPU view
    NoView,
    /// a page the page-mapping method never named: the CPU view at the same offset (this
    /// address of it)
    Same(usize),
    /// the mapped page: this byte's address where it is kept; `tile`: a tile may show it
    Page { at: usize, tile: bool },
    /// nothing (zeros): unmapped, or no page behind it
    Nothing,
}

/// What `va` shows. One atomic load more than `source` while nothing is mapped.
pub fn shows(va: usize) -> Shows {
    if MAPPED.load(Ordering::Acquire) != 0 {
        let p = read_pages();
        if let Some(e) = p.shown.get(&(va & !(PAGE - 1))) {
            return if e.at == 0 { Shows::Nothing } else { Shows::Page { at: e.at + (va & (PAGE - 1)), tile: e.tile } };
        }
    }
    source(va).map_or(Shows::NoView, Shows::Same)
}

/// The first and the last 64 KiB page of `[va, va + len)` (`len` 0: one byte).
fn span(va: usize, len: usize) -> (usize, usize) {
    (va & !(PAGE - 1), va.saturating_add(len.max(1) - 1) & !(PAGE - 1))
}

/// Where the pages of `[va, va + len)` are read: `None` when the page-mapping method named
/// none of them. Else `at` gets one address for each 64 KiB page from `va`'s on: where the
/// mapped page is kept, 0 for nothing, and for a page never named the CPU view's same
/// offset (outside a view the page itself) with bit 0 set (read as any title memory). The
/// counts: [kept elsewhere, kept at the CPU view's same offset, never named, nothing].
pub fn resolve(va: usize, len: usize, at: &mut Vec<usize>) -> Option<[u32; 4]> {
    at.clear();
    if MAPPED.load(Ordering::Acquire) == 0 {
        return None;
    }
    let (first, last) = span(va, len);
    let view = STATE.lock().unwrap().gpu.range(..=first).next_back().map(|(&g, &(size, c))| (g, size, c));
    let same = |g: usize| match view {
        Some((b, size, c)) if g >= b && g < b + size => c + (g - b),
        _ => g,
    };
    let p = read_pages();
    if p.shown.range(first..=last).next().is_none() {
        return None;
    }
    let mut counts = [0u32; 4];
    let mut g = first;
    loop {
        at.push(match p.shown.get(&g) {
            None => {
                counts[2] += 1;
                same(g) | 1
            }
            Some(e) if e.at == 0 => {
                counts[3] += 1;
                0
            }
            Some(e) => {
                counts[(e.at == same(g)) as usize] += 1;
                e.at
            }
        });
        if g == last {
            break;
        }
        g += PAGE;
    }
    Some(counts)
}

/// How many of the 64 KiB pages of `[va, va + len)` the page-mapping method left with nothing, and
/// how many there are.
pub fn unmapped_pages(va: usize, len: usize) -> (usize, usize) {
    let (first, last) = span(va, len);
    let gone = read_pages().shown.range(first..=last).filter(|(_, e)| e.at == 0).count();
    (gone, (last - first) / PAGE + 1)
}

/// Relative sorted disjoint mapped `(start, end)` byte runs inside `[va, va + len)` using ONE
/// `shown` range scan (`e.at == 0` marks a gone/unmapped page, matching `unmapped_pages`, even
/// when `place_gone` kept `e.page` non-zero).
pub fn shown_mapped_runs(va: usize, len: usize) -> Vec<(u64, u64)> {
    if va == 0 || len == 0 {
        return Vec::new();
    }
    let end = va.saturating_add(len);
    let (first, last) = span(va, len);
    let mut runs: Vec<(u64, u64)> = Vec::new();
    let mut cur_start: u64 = 0;
    let p = read_pages();
    for (&addr, e) in p.shown.range(first..=last) {
        if e.at != 0 {
            continue;
        }
        let page_e = addr.saturating_add(PAGE);
        let rel_s = addr.max(va).saturating_sub(va) as u64;
        let rel_e = page_e.min(end).saturating_sub(va) as u64;
        if rel_s > cur_start {
            if let Some(last_r) = runs.last_mut().filter(|r| r.1 == cur_start) {
                last_r.1 = rel_s;
            } else {
                runs.push((cur_start, rel_s));
            }
        }
        if rel_e > cur_start {
            cur_start = rel_e;
        }
    }
    let len_u = len as u64;
    if cur_start < len_u {
        if let Some(last_r) = runs.last_mut().filter(|r| r.1 == cur_start) {
            last_r.1 = len_u;
        } else {
            runs.push((cur_start, len_u));
        }
    }
    runs
}

/// Whether the page-mapping method named a page of `[va, va + len)`.
pub fn touched(va: usize, len: usize) -> bool {
    if MAPPED.load(Ordering::Acquire) == 0 {
        return false;
    }
    let (first, last) = span(va, len);
    read_pages().shown.range(first..=last).next().is_some()
}

/// Whether any page of a GPU view is in the record.
pub fn any_mapped() -> bool {
    MAPPED.load(Ordering::Acquire) != 0
}

/// `(index, physical_page)` for each 64 KiB GPU-view page `first + index * PAGE` (`index` in
/// `0..count`) explicitly recorded by `CopyPageMappingsBatchX` (`physical_page == 0` means
/// unmapped). Takes only the leaf `PAGES` read lock (one atomic load when nothing is mapped) and
/// uses a single `BTreeMap::range` scan rather than `count` per-page tree walks.
pub fn shown_pages_at(first: usize, count: usize) -> Vec<(usize, usize)> {
    if count == 0 || MAPPED.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let p = read_pages();
    shown_pages_at_in(&p, first, count)
}

/// Non-blocking variant of [`shown_pages_at`], returning `None` on lock contention.
pub fn try_shown_pages_at(first: usize, count: usize) -> Option<Vec<(usize, usize)>> {
    if count == 0 || MAPPED.load(Ordering::Acquire) == 0 {
        return Some(Vec::new());
    }
    let p = match PAGES.try_read() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    Some(shown_pages_at_in(&p, first, count))
}

fn shown_pages_at_in(p: &Pages, first: usize, count: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    collect_shown_pages(p, first, count, &mut out);
    out
}

pub(super) fn shown_pages_at_into(first: usize, count: usize, out: &mut Vec<(usize, usize)>) {
    out.clear();
    if count == 0 || !any_mapped() {
        return;
    }
    let p = read_pages();
    collect_shown_pages(&p, first, count, out);
}

fn collect_shown_pages(p: &Pages, first: usize, count: usize, out: &mut Vec<(usize, usize)>) {
    if p.shown.is_empty() {
        return;
    }
    match count.checked_mul(PAGE).and_then(|bytes| first.checked_add(bytes)) {
        Some(end) => {
            for (&addr, e) in p.shown.range(first..end) {
                let off = addr - first;
                if off % PAGE == 0 {
                    out.push((off / PAGE, e.page));
                }
            }
        }
        None => {
            for (&addr, e) in p.shown.range(first..) {
                let off = addr - first;
                if off % PAGE == 0 {
                    let idx = off / PAGE;
                    if idx >= count {
                        break;
                    }
                    out.push((idx, e.page));
                }
            }
        }
    }
}

/// The calls of the page-mapping method recorded so far.
pub fn calls() -> u64 {
    CALLS.load(Ordering::Acquire)
}

/// Whether the queue's page-mapping method is applied (`apply_batches`). Off
/// (UCL_PAGE_MAPPINGS=0) its queue slot is the stub it was and the record stays empty.
pub fn page_mappings() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = page_mappings_on(std::env::var("UCL_PAGE_MAPPINGS").ok().as_deref());
        if !on {
            crate::xlog_info!("kernelx: UCL_PAGE_MAPPINGS=0 – the queue's page mappings (CopyPageMappingsBatchX) are left out: a GPU-view page shows the CPU view at the same offset");
        }
        on
    })
}

/// UCL_PAGE_MAPPINGS `v`: on unless it is 0.
pub fn page_mappings_on(v: Option<&str>) -> bool {
    v.map_or(true, |v| v.trim() != "0")
}

/// Read-only preview of what `page_at(page, at, tile)` would move (`AWAY` held).
pub(super) fn peek_page_at(page: usize, at: usize, tile: bool) -> Option<Vec<(usize, usize, bool)>> {
    if MAPPED.load(Ordering::Acquire) == 0 {
        return None;
    }
    let p = read_pages();
    let moving: Vec<(usize, usize, bool)> = p
        .by_page
        .get(&page)?
        .iter()
        .filter_map(|&g| p.shown.get(&g).filter(|e| e.at != at || e.tile != tile).map(|e| (g, e.at, e.tile)))
        .collect();
    (!moving.is_empty()).then_some(moving)
}

/// UCL keeps physical page `page`'s bytes at `at` now (0: nowhere; `tile`: a tile may show
/// it there): the GPU-view pages that show it follow. A move is no change of what they show
/// (their call and their place in the log stay), but a page that gets its first place, or
/// loses it, is: its bytes appear or go. `None` when no page shows it elsewhere (one atomic
/// load while nothing is recorded); else the pages that followed, each with where it was kept
/// and whether a tile could show it there (`Shown::at`, `Shown::tile`).
/// Called on the moving thread with AWAY held, before the memory it left can go.
pub(super) fn page_at(page: usize, at: usize, tile: bool) -> Option<Vec<(usize, usize, bool)>> {
    if MAPPED.load(Ordering::Acquire) == 0 || !read_pages().by_page.contains_key(&page) {
        return None;
    }
    let mut p = write_pages();
    let moving: Vec<(usize, usize, bool)> =
        p.by_page.get(&page)?.iter().filter_map(|&g| p.shown.get(&g).filter(|e| e.at != at || e.tile != tile).map(|e| (g, e.at, e.tile))).collect();
    if moving.is_empty() {
        return None;
    }
    let call = calls();
    for &(g, was, _) in &moving {
        p.place(g, at, tile, ((was == 0) != (at == 0)).then_some(call));
    }
    drop(p);
    MOVED.fetch_add(moving.len() as u64, Ordering::Relaxed);
    Some(moving)
}

/// Physical page `page` was freed: the GPU-view pages that showed it show nothing from here
/// on (a change of what they show). Returns them. Caller holds AWAY.
pub(super) fn page_freed(page: usize) -> Vec<usize> {
    if MAPPED.load(Ordering::Acquire) == 0 || !read_pages().by_page.contains_key(&page) {
        return Vec::new();
    }
    let mut p = write_pages();
    let gone = p.by_page.get(&page).cloned().unwrap_or_default();
    let call = calls();
    for &g in &gone {
        p.set(g, 0, 0, false, call);
    }
    drop(p);
    crate::hle::d3d12x::vram::note_physical_remap_pages(&gone);
    gone
}

/// The memory `[base, base + len)` was released: the shown pages kept there have no place
/// from now on (they show nothing until their page is placed again; a change of what they
/// show). Returns those GPU-view pages.
pub(super) fn place_gone(base: usize, len: usize) -> Vec<usize> {
    if MAPPED.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let end = base.saturating_add(len);
    if read_pages().by_at.range((base, 0)..(end, 0)).next().is_none() {
        return Vec::new();
    }
    let mut p = write_pages();
    let gone: Vec<usize> = p.by_at.range((base, 0)..(end, 0)).map(|&(_, g)| g).collect();
    let call = calls();
    for &g in &gone {
        p.place(g, 0, false, Some(call));
    }
    drop(p);
    crate::hle::d3d12x::vram::note_physical_remap_pages(&gone);
    gone
}

/// The GPU-view pages in `[lo, hi)` whose content changed after cursor `seen` (0 at first),
/// each once, with the call that last changed it, in the order of their last change – at
/// most `most` – and the cursor to pass next. Nothing is drained: each reader keeps a cursor
/// of its own. One atomic load when nothing changed.
pub fn changes_since(seen: u64, lo: usize, hi: usize, most: usize) -> (u64, Vec<(usize, u64)>) {
    let mut out = Vec::new();
    if CHANGE_SEQ.load(Ordering::Acquire) == seen {
        return (seen, out);
    }
    let p = read_pages();
    let mut cursor = seen;
    for (&seq, &g) in p.log.range(seen.saturating_add(1)..) {
        if g >= lo && g < hi {
            if out.len() >= most {
                return (cursor, out);
            }
            out.push((g, p.shown.get(&g).map_or(0, |e| e.call)));
        }
        cursor = seq;
    }
    (p.seq.max(cursor), out)
}

/// The GPU-view pages a CPU write reaches, added to `out` for `dirty` (sorted 4 KiB pages
/// written): each written page of a place where a mapped page is kept, at every GPU-view
/// page that shows it; and a written page of a CPU view at its GPU-view page when the
/// page-mapping method never named that one (it shows the CPU view at the same offset). A
/// GPU-view page that is mapped or unmapped gets nothing from the CPU view under it.
pub fn views_of_written(dirty: &[usize], out: &mut Vec<usize>) {
    if MAPPED.load(Ordering::Acquire) == 0 || dirty.is_empty() {
        return;
    }
    // (GPU view, size, CPU view)
    let pairs: Vec<(usize, usize, usize)> = STATE.lock().unwrap().gpu.iter().map(|(&g, &(n, c))| (g, n, c)).collect();
    let p = read_pages();
    let mut i = 0;
    while i < dirty.len() {
        let page = dirty[i] & !(PAGE - 1);
        let n = dirty[i..].iter().take_while(|&&d| d & !(PAGE - 1) == page).count();
        let written = &dirty[i..i + n];
        for &(_, g) in p.by_at.range((page, 0)..=(page, usize::MAX)) {
            out.extend(written.iter().map(|&d| g + (d - page)));
        }
        for &(gv, size, c) in &pairs {
            if page >= c && page < c + size && !p.shown.contains_key(&(gv + (page - c))) {
                out.extend(written.iter().map(|&d| gv + (d - c)));
            }
        }
        i += n;
    }
}

/// The 2 MiB blocks that hold the place of a shown page, as (start, end), in order.
pub fn shown_blocks() -> Vec<(usize, usize)> {
    if MAPPED.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mut v: Vec<(usize, usize)> = read_pages()
        .blocks
        .keys()
        .map(|&b| (b << WATCH_BLOCK_SHIFT, (b + 1) << WATCH_BLOCK_SHIFT))
        .collect();
    v.sort_unstable();
    v
}

/// The 2 MiB place blocks backing mapped GPU-view pages whose GPU-view address lies inside one of
/// `gpu_blocks` (2 MiB block indices `va >> WATCH_BLOCK_SHIFT`), plus the total byte span of all
/// unfiltered 2 MiB mirror place blocks for diagnostics. Avoids write-watching gigabytes of
/// mapped mirror pool pages that have no live CPU-backed texture consumer (sparse tiles already
/// watch their own backing CPU ranges via `sparse::mapped_ranges`).
pub fn shown_blocks_for_gpu_blocks(gpu_blocks: &[usize]) -> (Vec<(usize, usize)>, usize) {
    if MAPPED.load(Ordering::Acquire) == 0 {
        return (Vec::new(), 0);
    }
    let p = read_pages();
    let all_bytes = p.blocks.len() << WATCH_BLOCK_SHIFT;
    if gpu_blocks.is_empty() || p.shown.is_empty() {
        return (Vec::new(), all_bytes);
    }
    let mut at_blocks = BTreeSet::new();
    for &gb in gpu_blocks {
        let Some(lo) = gb.checked_shl(WATCH_BLOCK_SHIFT as u32) else { continue };
        let hi = lo.saturating_add(WATCH_BLOCK);
        for (_, e) in p.shown.range(lo..hi) {
            if e.at != 0 {
                at_blocks.insert(e.at >> WATCH_BLOCK_SHIFT);
            }
        }
    }
    let ranges = at_blocks
        .into_iter()
        .map(|b| (b << WATCH_BLOCK_SHIFT, (b + 1) << WATCH_BLOCK_SHIFT))
        .collect();
    (ranges, all_bytes)
}

mod watch_runs;
mod watch_delta;

/// Exact 64 KiB place spans (`(start, end)`, merged when contiguous) backing mapped GPU-view
/// pages whose GPU-view address lies inside one of `gpu_blocks` (2 MiB block indices
/// `va >> WATCH_BLOCK_SHIFT`), plus the total byte span of all unfiltered 2 MiB mirror place
/// blocks for diagnostics. Emits exact 64 KiB `PAGE` spans instead of rounding each mapped
/// pool page up to an entire 2 MiB block.
pub fn shown_ranges_for_gpu_blocks(gpu_blocks: &[usize]) -> (Vec<(usize, usize)>, usize) {
    if MAPPED.load(Ordering::Acquire) == 0 {
        return (Vec::new(), 0);
    }
    let mode = watch_runs::mode();
    let p = read_pages();
    let all_bytes = p.blocks.len() << WATCH_BLOCK_SHIFT;
    if gpu_blocks.is_empty() || p.shown.is_empty() {
        return (Vec::new(), all_bytes);
    }
    let delta = watch_delta::mode();
    let candidate = if delta != 0 && mode != 2 && gpu_blocks.len() >= 128 && p.shown.len() >= 4096 {
        p.watch_delta.update(&p.shown, gpu_blocks)
    } else {
        None
    };
    if delta == 1 {
        if let Some(result) = candidate { return (result, all_bytes); }
    }
    let (ranges, used, differs) = watch_runs::build(&p.shown, gpu_blocks, if delta == 2 && mode != 2 { 0 } else { mode });
    let checked = delta == 2 && candidate.is_some();
    let mismatch = checked && candidate.as_ref() != Some(&ranges);
    if mismatch { p.watch_delta.disable(); }
    drop(p);
    if delta == 2 {
        watch_delta::report(checked, mismatch);
    }
    if mode == 2 {
        watch_runs::note_verify(used, differs);
    }
    (ranges, all_bytes)
}

/// Changes each time a place block or `(gpu_view_block, place_page)` pair comes to hold a
/// shown page, or ceases to.
pub fn shown_gen() -> u64 {
    SHOWN_GEN.load(Ordering::Acquire)
}

/// Serialize an opportunistic mirror-plan hit with the same writers as a fresh range lookup.
/// A writer updates its indexes before publishing SHOWN_GEN, so an atomic-only check is insufficient.
pub(crate) fn watch_generation_matches(expected: u64) -> bool {
    let _pages = read_pages();
    shown_gen() == expected
}

#[cfg(test)]
pub(crate) fn set_for_watch_test(g: usize, page: usize, at: usize) {
    write_pages().set(g, page, at, false, 1);
}

#[cfg(test)]
pub(crate) fn unset_for_watch_test(g: usize) {
    write_pages().unset(g);
}

#[cfg(test)]
pub(crate) struct TestPairGuard {
    gpu: usize,
}

#[cfg(test)]
impl Drop for TestPairGuard {
    fn drop(&mut self) {
        let mut s = STATE.lock().unwrap();
        if s.gpu.remove(&self.gpu).is_some() {
            PAIRS.fetch_sub(1, Ordering::Release);
        }
    }
}

#[cfg(test)]
pub(crate) fn test_pair_guard(gpu: usize, cpu: usize, size: usize) -> TestPairGuard {
    let mut s = STATE.lock().unwrap();
    if s.gpu.insert(gpu, (size, cpu)).is_none() {
        PAIRS.fetch_add(1, Ordering::Release);
    }
    TestPairGuard { gpu }
}

/// The GPU-view pages that followed their physical page to another place so far.
pub fn moved_pages() -> u64 {
    MOVED.load(Ordering::Relaxed)
}

/// What the record says of GPU-view page `g` (a test's own pages).
#[cfg(test)]
pub(super) fn shown_at(g: usize) -> Option<Shown> {
    read_pages().shown.get(&g).copied()
}

#[cfg(test)]
mod shown_pages_tests {
    #![cfg(feature = "t-core-host")]
    use super::*;

    #[test]
    fn shown_pages_at_range_scan_returns_exact_indices_and_pages() {
        let base = 0x5_8000_0000usize;
        {
            let mut p = write_pages();
            p.set(base + PAGE, 16, base + PAGE, false, 1);
            p.set(base + 3 * PAGE, 0, 0, false, 2);
            p.set(base + 4 * PAGE, 48, base + 4 * PAGE, false, 3);
            p.set(base + 5 * PAGE, 64, base + 5 * PAGE, false, 4);
        }
        assert_eq!(shown_pages_at(base, 0), Vec::new());
        assert_eq!(shown_pages_at(base + 6 * PAGE, 4), Vec::new());
        assert_eq!(shown_pages_at(base, 5), vec![(1, 16), (3, 0), (4, 48)]);
        assert_eq!(shown_pages_at(base + PAGE, 5), vec![(0, 16), (2, 0), (3, 48), (4, 64)]);
        // Unaligned start skips page-aligned entries that do not fall on `first + i * PAGE`.
        assert_eq!(shown_pages_at(base + 0x1000, 4), Vec::new());
        {
            let mut p = write_pages();
            for i in [1, 3, 4, 5] {
                p.unset(base + i * PAGE);
            }
        }
    }

    #[test]
    fn set_place_and_unset_publish_mapped_and_shown_gen_consistently() {
        let gpu = 0x5_9000_0000usize;
        let place1 = 0x5_A000_0000usize;
        let place2 = 0x5_A200_0000usize;
        let gpu_blk = gpu >> WATCH_BLOCK_SHIFT;

        let gen0 = shown_gen();
        {
            let mut p = write_pages();
            assert!(p.set(gpu, 100, place1, false, 1));
        }
        let gen1 = shown_gen();
        assert!(gen1 > gen0, "set must bump SHOWN_GEN after publishing MAPPED");
        assert!(any_mapped());
        assert!(blocks_scoped_barrier(gpu + 4, 4), "mapped GPU view must block scoped barrier");
        assert!(blocks_scoped_barrier(place1 + 4, 4), "physical backing page in by_at must block scoped barrier");
        assert!(
            blocks_scoped_barrier(place1 - 16, 32),
            "range crossing into physical backing page must block scoped barrier"
        );
        assert!(!blocks_scoped_barrier(place2 + 4, 4), "unmapped unrelated address must not block");
        {
            let _w = write_pages();
            assert!(
                blocks_scoped_barrier(place2 + 4, 4),
                "PAGES writer contention must fail closed without blocking"
            );
        }
        let (blocks1, all1) = shown_blocks_for_gpu_blocks(&[gpu_blk]);
        assert!(blocks1.contains(&(place1, place1 + WATCH_BLOCK)));
        assert!(all1 >= WATCH_BLOCK);

        {
            let mut p = write_pages();
            p.place(gpu, place2, false, None);
        }
        let gen2 = shown_gen();
        assert!(gen2 > gen1, "place across 2 MiB blocks must bump SHOWN_GEN");
        assert!(!blocks_scoped_barrier(place1 + 4, 4), "moved-away backing page must clear");
        assert!(blocks_scoped_barrier(place2 + 4, 4), "new backing page must block scoped barrier");
        let (blocks2, _) = shown_blocks_for_gpu_blocks(&[gpu_blk]);
        assert!(!blocks2.contains(&(place1, place1 + WATCH_BLOCK)));
        assert!(blocks2.contains(&(place2, place2 + WATCH_BLOCK)));

        {
            let mut p = write_pages();
            p.unset(gpu);
        }
        let gen3 = shown_gen();
        assert!(gen3 > gen2, "unset of last page in block must bump SHOWN_GEN");
        assert!(!blocks_scoped_barrier(gpu + 4, 4), "unset GPU view must clear");
        assert!(!blocks_scoped_barrier(place2 + 4, 4), "unset backing page must clear");
        let (blocks3, _) = shown_blocks_for_gpu_blocks(&[gpu_blk]);
        assert!(!blocks3.contains(&(place2, place2 + WATCH_BLOCK)));
    }

    #[test]
    fn shown_ranges_for_gpu_blocks_emits_and_merges_exact_64k_pages_and_bumps_shown_gen() {
        let gpu = 0x5_B000_0000usize;
        let pool = 0x5_C000_0000usize;
        let gpu_blk = gpu >> WATCH_BLOCK_SHIFT;
        let unrelated_blk = gpu_blk + 16;

        let g0 = shown_gen();
        {
            let mut p = write_pages();
            assert!(p.set(gpu, 1, pool + PAGE, false, 1));
        }
        let g1 = shown_gen();
        assert!(g1 > g0, "mapping first 64 KiB page must bump shown_gen");
        let (r1, all1) = shown_ranges_for_gpu_blocks(&[gpu_blk]);
        assert!(all1 >= WATCH_BLOCK);
        assert_eq!(
            r1,
            vec![(pool + PAGE, pool + 2 * PAGE)],
            "single mapped 64 KiB page must yield an exact 64 KiB span, not a 2 MiB block"
        );
        assert!(shown_ranges_for_gpu_blocks(&[unrelated_blk]).0.is_empty());

        // Map a second contiguous page and a third separated page inside the SAME 2 MiB
        // `(gpu_blk, pool >> 21)` block pair. Both must bump `shown_gen()` and appear accurately.
        {
            let mut p = write_pages();
            assert!(p.set(gpu + 2 * PAGE, 2, pool + 2 * PAGE, false, 2));
        }
        let g2 = shown_gen();
        assert!(g2 > g1, "new 64 KiB page in same 2 MiB block must bump shown_gen");

        {
            let mut p = write_pages();
            assert!(p.set(gpu + 4 * PAGE, 3, pool + 8 * PAGE, false, 3));
        }
        let g3 = shown_gen();
        assert!(g3 > g2, "disjoint 64 KiB page in same 2 MiB block must bump shown_gen");

        let (r2, _) = shown_ranges_for_gpu_blocks(&[gpu_blk]);
        assert_eq!(
            r2,
            vec![
                (pool + PAGE, pool + 3 * PAGE),
                (pool + 8 * PAGE, pool + 9 * PAGE),
            ],
            "contiguous 64 KiB pages must merge while separate pages keep exact 64 KiB bounds"
        );

        // Clean up.
        {
            let mut p = write_pages();
            for off in [0, 2 * PAGE, 4 * PAGE] {
                p.unset(gpu + off);
            }
        }
    }

    #[test]
    fn same_backing_proves_pair_and_rejects_remapped_pages() {
        let cpu = 0x5_E000_0000usize;
        let gpu = 0x5_F000_0000usize;
        let gpu2 = 0x6_1000_0000usize;
        let other = 0x6_0000_0000usize;
        let size = 4 * PAGE;
        assert!(same_backing(cpu, cpu, PAGE));
        assert!(!same_backing(cpu, gpu, PAGE));
        let _p1 = test_pair_guard(gpu, cpu, size);
        let _p2 = test_pair_guard(gpu2, cpu, size);
        assert!(same_backing(gpu + 0x100, cpu + 0x100, 2 * PAGE));
        assert!(same_backing(cpu + 0x100, gpu + 0x100, 2 * PAGE));
        assert!(same_backing(gpu + 0x100, gpu2 + 0x100, 2 * PAGE));
        assert!(!same_backing(gpu, other, PAGE));
        assert!(!same_backing(gpu, cpu, size + PAGE));
        {
            let mut p = write_pages();
            assert!(p.set(gpu + PAGE, 1, other, false, 1));
        }
        assert!(same_backing(gpu, cpu, PAGE));
        assert!(!same_backing(gpu, cpu, 2 * PAGE));
        assert!(!same_backing(gpu, gpu2, 2 * PAGE));
        {
            let mut p = write_pages();
            p.unset(gpu + PAGE);
        }
        assert!(same_backing(gpu, cpu, 2 * PAGE));
        assert!(same_backing(gpu, gpu2, 2 * PAGE));
    }

    #[test]
    fn shown_mapped_runs_treats_place_gone_page_as_unmapped() {
        let gpu = 0x7100_0000_0000usize;
        let pool = 0x6200_0000_0000usize;
        let total = 2 * PAGE;
        {
            let mut p = write_pages();
            assert!(p.set(gpu, 11, pool, false, 1));
            assert!(p.set(gpu + PAGE, 12, pool + PAGE, false, 2));
        }
        let before = shown_mapped_runs(gpu, total);
        let bytes_before: u64 = before.iter().map(|&(s, e)| e - s).sum();
        assert_eq!(bytes_before, total as u64);

        // `place_gone` clears `at` to 0 while keeping `page` non-zero (matching `unmapped_pages`).
        let _ = place_gone(pool, PAGE);
        let (gone, all) = unmapped_pages(gpu, total);
        assert_eq!((gone, all), (1, 2));
        let after = shown_mapped_runs(gpu, total);
        let bytes_after: u64 = after.iter().map(|&(s, e)| e - s).sum();
        assert_eq!(after, vec![(PAGE as u64, total as u64)]);
        assert_eq!(bytes_after, PAGE as u64, "place_gone on 1 of 2 pages must leave half of bytes mapped");

        let mut p = write_pages();
        p.unset(gpu);
        p.unset(gpu + PAGE);
    }
}

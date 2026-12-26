//! GPU-view mirror sources, ask/remap queues, `copy_and_move`, mirror tile management, and dirty-write mirroring.

use super::*;

/// Window tiles asked for by `map_mirror`: each is queued once, until it is forgotten
/// (`forget_mirrors`) or left out (`State::map_mirrors`).
pub(super) static MIRROR_ASKED: super::super::sharded::Sharded<()> = super::super::sharded::Sharded::new();
/// How often a tile left `MIRROR_ASKED` (a view that went, a tile given back with its source):
/// whoever remembers having asked (`gpu_view_demand`'s threads) asks again.
pub(super) static MIRROR_FORGOTTEN: AtomicU64 = AtomicU64::new(0);

/// How far into each view window the title's asks reach, counted before the window's buffer cap
/// (`UCL_VIEW_WINDOW_MB`) leaves any out. Only tiles with a CPU page behind them count. For the
/// log; nothing is decided from it.
pub(super) struct ViewDemand {
    /// Highest end of an asked tile, from the window's start.
    end: [AtomicU64; crate::gpu::uma::MAX_HEAP_WINDOWS],
    /// Asks past the cap. Such a tile may be asked for again and is counted each time.
    past_cap: [AtomicU64; crate::gpu::uma::MAX_HEAP_WINDOWS],
    /// The 2 MiB blocks an asked tile lay in, one bit each: what a window mapped only where the
    /// title uses it would take in page tables.
    blocks: [[AtomicU64; BLOCK_WORDS]; crate::gpu::uma::MAX_HEAP_WINDOWS],
}

/// What one CPU page table of the PS5 maps.
const BLOCK: usize = 2 << 20;
const BLOCK_WORDS: usize = crate::gpu::uma::WINDOW / BLOCK / 64;

pub(super) static VIEW_DEMAND: ViewDemand = ViewDemand::new();

impl ViewDemand {
    pub(super) const fn new() -> Self {
        ViewDemand {
            end: [const { AtomicU64::new(0) }; crate::gpu::uma::MAX_HEAP_WINDOWS],
            past_cap: [const { AtomicU64::new(0) }; crate::gpu::uma::MAX_HEAP_WINDOWS],
            blocks: [const { [const { AtomicU64::new(0) }; BLOCK_WORDS] }; crate::gpu::uma::MAX_HEAP_WINDOWS],
        }
    }

    /// The title asked for the tile `off` bytes into view window `k`, whose buffer has `cap` bytes.
    pub(super) fn note(&self, k: usize, off: usize, cap: usize) {
        self.end[k].fetch_max((off + TILE) as u64, Ordering::Relaxed);
        let block = off / BLOCK;
        self.blocks[k][block / 64].fetch_or(1 << (block % 64), Ordering::Relaxed);
        if off >= cap {
            self.past_cap[k].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The memory report's line: the windows asked for so far. None: none was.
    pub(super) fn line(&self, cap: impl Fn(usize) -> usize) -> Option<String> {
        let windows: Vec<String> = (0..self.end.len())
            .filter_map(|k| {
                let end = self.end[k].load(Ordering::Relaxed);
                let past = self.past_cap[k].load(Ordering::Relaxed);
                // (a word of the bits is 128 MiB, half a word 64 MiB)
                let (mut blocks, mut parts) = (0, 0);
                for word in &self.blocks[k] {
                    let word = word.load(Ordering::Relaxed);
                    blocks += word.count_ones();
                    parts += u32::from(word as u32 != 0) + u32::from(word >> 32 != 0);
                }
                (end != 0).then(|| {
                    format!(
                        "v{k} asked_end={}M/{}M past_cap={past} blocks_2M={blocks} parts_64M={parts}",
                        end.div_ceil(1 << 20),
                        cap(k) >> 20
                    )
                })
            })
            .collect();
        (!windows.is_empty()).then(|| format!("sparse view demand: {}", windows.join(", ")))
    }
}

/// Counts up whenever a tile that was asked for may be asked for again (`map_mirror` would
/// queue it): a caller that keeps what it asked for forgets it when this changes.
pub fn mirror_asks_forgotten() -> u64 {
    MIRROR_FORGOTTEN.load(Ordering::Acquire)
}

/// Tile `t` is asked for no more.
pub(super) fn forget_ask(t: usize) {
    if MIRROR_ASKED.remove(t).is_some() {
        MIRROR_FORGOTTEN.fetch_add(1, Ordering::Release);
        #[cfg(test)]
        tests::ASKS_FORGOTTEN.with(|n| n.set(n.get() + 1));
    }
}
/// The tiles asked for that no submit has taken yet. A lock of its own: `map_mirror` is called
/// while recording, on any thread, and never waits for `STATE`.
pub(super) static MIRROR_ASKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
pub(super) static MIRROR_ASKING: AtomicBool = AtomicBool::new(false);

/// What a thread that decommits or moves the title's CPU memory needs to know of the tiles over
/// CPU views, and what a submit needs to know of those decommits. Lock order:
/// `AWAY -> STATE -> SOURCES -> kernelx::mirrors::PAGES` (`mirrors::page_at` may run with
/// `SOURCES` held; `PAGES` takes no other lock, and `SOURCES` never takes `STATE`, `AWAY`, or
/// `mirrors::STATE`). A decommit or unshown move asks it with no `STATE` (most touch memory no
/// tile shows), a submit with `STATE` held.
#[derive(Default)]
pub(super) struct Sources {
    /// `State::src_runs`, changed with it (`link_mirror`, `unlink_mirror`)
    pub(super) runs: BTreeMap<usize, usize>,
    /// the pages `[start, end)` of decommits under way (`source_decommit`): told, Windows not
    /// done yet. A submit takes them as holes, whatever Windows says of them for now
    pub(super) freeing: Vec<(usize, usize)>,
    /// Bumped under this lock on every first link (`add_run`), so a moving page that copied
    /// without `STATE` detects a tile that was linked, landed in, and unlinked during the copy.
    link_gen: u64,
}

impl Sources {
    /// Whether tiles show any of `[a, end)`
    pub(super) fn shows(&self, a: usize, end: usize) -> bool {
        self.runs.range(..end).next_back().is_some_and(|(_, &e)| e > a)
    }

    fn add_run(&mut self, start: usize, end: usize) {
        early_add(&mut self.runs, start, end);
        self.link_gen = self.link_gen.wrapping_add(1);
    }
}

pub(super) static SOURCES: Mutex<Sources> = Mutex::new(Sources { runs: BTreeMap::new(), freeing: Vec::new(), link_gen: 0 });

pub(super) fn lock_sources(m: &Mutex<Sources>) -> std::sync::MutexGuard<'_, Sources> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A decommit of the pages of `[a, a + n)` begins: submits take them as holes until it ends
/// (`freeing_ends` with the span returned). True: tiles show some of them, and the state has to
/// be told before Windows frees them. Either a submit linked a tile there before this (and the
/// state is told), or it links it after and finds the pages here (in the one lock, in turn).
pub(super) fn freeing_begins(m: &Mutex<Sources>, a: usize, n: usize) -> ((usize, usize), bool) {
    let span = page_span(a, n);
    let mut l = lock_sources(m);
    l.freeing.push(span);
    (span, l.shows(span.0, span.1))
}

/// The decommit of `span` (`freeing_begins`) is done.
pub(super) fn freeing_ends(m: &Mutex<Sources>, span: (usize, usize)) {
    let mut l = lock_sources(m);
    if let Some(i) = l.freeing.iter().position(|&f| f == span) {
        l.freeing.swap_remove(i);
    }
}

#[cfg(test)]
pub(crate) struct TestSourceRunGuard(usize, usize);

#[cfg(test)]
impl Drop for TestSourceRunGuard {
    fn drop(&mut self) {
        early_remove(&mut lock_sources(&SOURCES).runs, self.0, self.1);
    }
}

#[cfg(test)]
pub(crate) fn register_test_source_run(start: usize, end: usize) -> TestSourceRunGuard {
    lock_sources(&SOURCES).add_run(start, end);
    TestSourceRunGuard(start, end)
}

/// Check whether any GPU-view tile currently shows `[from, from + TILE)` and return the current
/// `Sources::link_gen`.
pub(crate) fn sources_shows_with_gen(from: usize) -> (bool, u64) {
    let l = lock_sources(&SOURCES);
    (l.shows(from, from + TILE), l.link_gen)
}

/// Acquire `SOURCES` and, if `from` is still unshown and `link_gen` has not changed since
/// `seen_gen` (when provided), execute `publish` (`mirrors::page_at`) with `SOURCES` held so no
/// first link over `from` can slip between the check and the publish. Returns `None` when the
/// caller must fall back to `copy_and_move` under `STATE`.
pub(crate) fn publish_if_unshown<R>(from: usize, seen_gen: Option<u64>, publish: impl FnOnce() -> R) -> Option<R> {
    let l = lock_sources(&SOURCES);
    if seen_gen.is_some_and(|g| l.link_gen != g) || l.shows(from, from + TILE) {
        return None;
    }
    Some(publish())
}

/// What window tile `g` shows (`tile_shows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Under {
    /// not in a GPU view
    NoView,
    /// nothing (zeros): unmapped by the queue's page mappings, no page behind it, or a page kept
    /// where kernelx does not see the memory go (no tile may show it there)
    Nothing,
    /// the 64 KiB-aligned CPU tile: the CPU view's at the same offset, or where the page mapped
    /// there is kept
    Cpu(usize),
}

/// What window tile `g` of a GPU view shows (`kernelx::mirrors::shows`; locks of its own, which
/// take no other: it may be asked with `STATE` held). While nothing is mapped, the CPU view's tile
/// as before.
pub(super) fn tile_shows(g: usize) -> Under {
    use crate::hle::kernelx::mirrors::{shows, Shows};
    match shows(g) {
        Shows::NoView => Under::NoView,
        Shows::Same(c) => Under::Cpu(c & !(TILE - 1)),
        Shows::Page { at, tile: true } => Under::Cpu(at & !(TILE - 1)),
        Shows::Page { .. } | Shows::Nothing => Under::Nothing,
    }
}

/// The 64 KiB-aligned CPU tile behind window tile `g` of a GPU view (`tile_shows`).
fn mirror_source_tile(g: usize) -> Option<usize> {
    match tile_shows(g) {
        Under::Cpu(c) => Some(c),
        _ => None,
    }
}

/// 64 KiB of UCL's own, reserved and never committed: the source of a tile that shows nothing but
/// keeps its video memory, as a placed buffer maps its tiles once (`buffer_tiles`,
/// `remap_mirrors`). Its pages are always holes: nothing scans it, and no copy back lands there.
/// 0: there was no address space for it, and nothing may be linked to it.
pub(super) fn no_source() -> usize {
    #[cfg(test)]
    if tests::NO_SOURCE_FAILS.with(|c| c.get()) {
        return 0;
    }
    static AT: ReservedOnce = ReservedOnce::new();
    AT.get(|| {
        use windows_sys::Win32::System::Memory::MEM_RESERVE;
        unsafe { VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE, PAGE_NOACCESS) as usize }
    })
}

/// An address reserved once and kept. A try that fails (0) is not: the next one may find room.
pub(super) struct ReservedOnce {
    at: AtomicUsize,
    trying: Mutex<()>,
}

impl ReservedOnce {
    pub(super) const fn new() -> Self {
        Self { at: AtomicUsize::new(0), trying: Mutex::new(()) }
    }

    pub(super) fn get(&self, reserve: impl FnOnce() -> usize) -> usize {
        let at = self.at.load(Ordering::Acquire);
        if at != 0 {
            return at;
        }
        let _one = self.trying.lock().unwrap_or_else(|e| e.into_inner());
        let mut at = self.at.load(Ordering::Acquire);
        if at == 0 {
            at = reserve();
            self.at.store(at, Ordering::Release);
        }
        at
    }
}

/// Window tiles whose page the queue's page mappings changed (`remapped`), for the next submit to
/// link again (`State::remap_mirrors`). A lock of its own, as `MIRROR_ASKS`.
pub(super) static REMAPS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
pub(super) static REMAPPING: AtomicBool = AtomicBool::new(false);

/// What the GPU-view tiles `tiles` show changed (`kernelx::mirrors`: a mapping, an unmap, a freed
/// page, a page that got or lost its place): those asked for (`map_mirror`) are linked again at
/// the next submit. Any thread; no state's lock.
pub fn remapped(tiles: &[usize]) {
    let asked: Vec<usize> = tiles.iter().copied().filter(|&t| MIRROR_ASKED.contains(t)).collect();
    if asked.is_empty() {
        return;
    }
    REMAPS.lock().unwrap().extend(asked);
    REMAPPING.store(true, Ordering::Release);
}

#[cfg(test)]
pub(crate) fn remaps_contains(tile: usize) -> bool {
    REMAPS.lock().unwrap_or_else(|e| e.into_inner()).contains(&tile)
}

#[cfg(test)]
pub(crate) fn clear_test_remap(tile: usize) {
    REMAPS.lock().unwrap_or_else(|e| e.into_inner()).retain(|&t| t != tile);
    MIRROR_ASKS.lock().unwrap_or_else(|e| e.into_inner()).retain(|&t| t != tile);
    MIRROR_ASKED.remove(tile);
}

#[cfg(test)]
pub(crate) fn set_before_copy_and_move_state(hook: Option<Box<dyn FnOnce()>>) {
    tests::BEFORE_COPY_AND_MOVE_STATE.with(|f| f.set(hook));
}

/// The tiles of `q` (`REMAPS`) join those waiting to be linked again (`State::remaps`). Past
/// `MIRROR_ASKS_MAX` the queue is sorted and each tile kept once: a page changed at every frame,
/// or by several calls, waits once, and the queue holds no more than the tiles asked for.
pub(super) fn take_remaps(remaps: &mut Vec<usize>, q: &mut Vec<usize>) {
    remaps.append(q);
    if remaps.len() > MIRROR_ASKS_MAX {
        remaps.sort_unstable();
        remaps.dedup();
    }
}

/// The physical page the GPU-view tiles `tiles` show moved from `from` to `to` (both 64 KiB
/// aligned; `whole`: its bytes were copied there): the tiles linked over `from` follow it now,
/// with their video memory (`State::retarget`). Called on the moving thread (kernelx, AWAY held)
/// before the memory at `from` can go. The state's lock only when tiles show `from` (it gives way
/// to submits).
pub unsafe fn moved(tiles: &[usize], from: usize, to: usize, whole: bool) {
    if tiles.is_empty() || from == 0 || to == 0 || !lock_sources(&SOURCES).shows(from, from + TILE) {
        return;
    }
    let mut g = lock_in_turn(&STATE, &SUBMITS_WAITING);
    let _held = holding(Holder::Sources);
    forget_released(&mut g);
    let Some(s) = g.as_mut() else { return };
    for &w in tiles {
        s.retarget(w, from, to, whole);
    }
}

pub(super) unsafe fn copy_and_move_in(
    state_lock: &Mutex<Option<State>>,
    waiting: &std::sync::atomic::AtomicUsize,
    to: usize,
    whole: bool,
    copy_and_publish: impl FnOnce() -> (usize, Vec<usize>),
) {
    #[cfg(test)]
    if let Some(f) = tests::BEFORE_COPY_AND_MOVE_STATE.with(|f| f.take()) {
        f();
    }
    let mut g = lock_in_turn(state_lock, waiting);
    let is_global = std::ptr::eq(state_lock, &STATE);
    let _held = is_global.then(|| holding(Holder::Sources));
    if is_global {
        forget_released(&mut g);
    }
    let (from, tiles) = copy_and_publish();
    if from == 0 || to == 0 || tiles.is_empty() {
        return;
    }
    let Some(s) = g.as_mut() else { return };
    for w in tiles {
        s.retarget(w, from, to, whole);
    }
}

/// Run the 64 KiB CPU copy, publish (`mirrors::page_at`), and `State::retarget` inside a single
/// `STATE` hold so no concurrent submit can link over `from`, no readback or immediate landing can
/// write into `from` between the copy and the retarget, and no reader or writer can observe `to`
/// before its bytes are copied. Always runs `copy_and_publish` even when `STATE` is `None`.
pub unsafe fn copy_and_move(
    to: usize,
    whole: bool,
    copy_and_publish: impl FnOnce() -> (usize, Vec<usize>),
) {
    copy_and_move_in(&STATE, &SUBMITS_WAITING, to, whole, copy_and_publish);
}

/// The GPU-view tiles linked again so far: [to show what the page mappings put there (or nothing),
/// that followed their page].
static VIEW_TILES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `VIEW_TILES` so far.
pub fn page_tiles() -> [u64; 2] {
    std::array::from_fn(|k| VIEW_TILES[k].load(Ordering::Relaxed))
}

/// The CPU tile a placed buffer's tile is linked over for what it shows: a tile that shows nothing
/// keeps its video memory over `no_source` (the buffer maps its tiles once). None: no view.
pub(super) fn buffer_source(under: Under) -> Option<usize> {
    match under {
        Under::Cpu(c) => Some(c),
        Under::Nothing => Some(no_source()).filter(|&n| n != 0),
        Under::NoView => None,
    }
}

/// The window tiles of `[va, va + len)` are to show the title's CPU view behind them (`va` in a
/// GPU view of its memory, `kernelx::mirrors`): video memory, filled from the CPU view and kept in
/// step with it, from the next submit on. Any thread; it waits for no submit (no `STATE`) and
/// asks Windows nothing. Tiles that are not in a sparse window or in a GPU view are left out
/// there. Returns how many of its tiles were queued now (the others were asked for before).
pub fn map_mirror(va: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let end = va.saturating_add(len);
    let mut new: Vec<usize> = Vec::new();
    let mut t = va & !(TILE - 1);
    while t < end {
        if MIRROR_ASKED.insert(t, ()).is_none() {
            new.push(t);
        }
        match t.checked_add(TILE) {
            Some(next) => t = next,
            None => break,
        }
    }
    if new.is_empty() {
        return 0;
    }
    let queued = new.len();
    if view_switches().stats {
        VIEW_ASKED.fetch_add(queued as u64, Ordering::Relaxed);
    }
    MIRROR_ASKS.lock().unwrap().extend(new);
    MIRROR_ASKING.store(true, Ordering::Release);
    queued
}

/// The title's CPU memory `[a, a + n)` is decommitted by `os` (the caller's VirtualFree, called
/// with no lock of UCL's held; its result is returned): the tiles shown over it have holes
/// there first (`source_decommitted`), and while `os` runs a submit takes those pages as holes,
/// whatever Windows says of them. Told only before the decommit, a submit in between asked Windows
/// about a page written before, found it still committed, read it as Windows freed it, and left it
/// committed in its tile for good (a later copy back or immediate wrote to it). The state's lock
/// is taken only when tiles show some of the range.
pub unsafe fn source_decommit<R>(a: usize, n: usize, os: impl FnOnce() -> R) -> R {
    if n == 0 {
        return os();
    }
    let (span, shown) = freeing_begins(&SOURCES, a, n);
    if shown {
        source_decommitted(a, n);
    }
    let r = os();
    freeing_ends(&SOURCES, span);
    r
}

/// `source_decommit` for a release of the title's CPU memory `[a, a + n)` by `os`: after it the
/// tiles over it are forgotten as well (`forget_mirrors`: the address may be given out anew),
/// before the pages stop being holes for submits. Drop the pair (`kernelx::mirrors::released`)
/// before `os` returns, so that no tile is linked over the address after the forget.
pub unsafe fn source_release<R>(a: usize, n: usize, os: impl FnOnce() -> R) -> R {
    if n == 0 {
        return os();
    }
    let (span, shown) = freeing_begins(&SOURCES, a, n);
    if shown {
        source_decommitted(a, n);
    }
    let r = os();
    forget_mirrors(a, n);
    freeing_ends(&SOURCES, span);
    r
}

/// The part of `source_decommit` that tells the state: the tiles shown over the title's CPU
/// memory `[a, a + n)` have holes there, cleared on the GPU (`sent = None` says the GPU holds
/// zeros), and a tile with no committed page left gives its video memory back. A submit's scan
/// reads those pages with the state's lock held: after this it does not – unless it asks Windows
/// before the decommit lands, which only `source_decommit` rules out (call that).
pub unsafe fn source_decommitted(a: usize, n: usize) {
    if n == 0 {
        return;
    }
    let (start, end) = page_span(a, n);
    if !lock_sources(&SOURCES).shows(start, end) {
        return;
    }
    let mut g = lock_in_turn(&STATE, &SUBMITS_WAITING);
    let _held = holding(Holder::Sources);
    forget_released(&mut g);
    let Some(s) = g.as_mut() else { return };
    s.source_decommitted_in(a, n);
}

/// `[a, a + n)` is no GPU view or CPU view any more (released, or the pair is gone): tiles in it,
/// or over CPU memory in it, show nothing from here on (their video memory goes back), and may be
/// asked for again (the addresses may be given out anew). Call it once the pair is dropped
/// (`kernelx::mirrors::released`): with no tile linked anywhere it takes no state's lock, and a
/// tile linked after that looks its pair up again (`State::take_asks`), so one of the two sees
/// the other.
pub fn forget_mirrors(a: usize, n: usize) {
    if n == 0 {
        return;
    }
    let end = a.saturating_add(n);
    // (out of the queue before out of the set: an ask in between finds the tile still asked
    // for, or stays queued, and the count after it has the thread ask again. The other way
    // round, an ask in between went with the queue and left the tile asked for, never mapped)
    MIRROR_ASKS.lock().unwrap().retain(|&t| !(t < end && t + TILE > a));
    #[cfg(test)]
    if let Some(f) = tests::BETWEEN_FORGETS.with(|f| f.take()) {
        f();
    }
    let mut asked: Vec<usize> = Vec::new();
    MIRROR_ASKED.for_each(|t, _| {
        if t < end && t + TILE > a {
            asked.push(t);
        }
    });
    for t in asked {
        forget_ask(t);
    }
    if lock_sources(&SOURCES).runs.is_empty() {
        return;
    }
    let mut g = lock_in_turn(&STATE, &SUBMITS_WAITING);
    let _held = holding(Holder::Sources);
    forget_released(&mut g);
    let Some(s) = g.as_mut() else { return };
    unsafe { s.forget_mirrors_in(a, end) };
}

/// The CPU address behind window address `va`, for what reads or writes the title's memory
/// there: `va` itself, unless it lies in a GPU view of the title's CPU memory, whose tiles show
/// their CPU view (`State::map_mirrors` takes them by the same rule), or where the page the
/// queue's page mappings put there is kept (wherever that is: the CPU reads and writes any). No
/// `STATE`.
pub fn cpu_of(va: usize) -> usize {
    use crate::hle::kernelx::mirrors::{shows, Shows};
    match shows(va) {
        Shows::Same(c) | Shows::Page { at: c, .. } => c,
        Shows::NoView | Shows::Nothing => va,
    }
}

/// Pure trigger deciding whether a sparse mirror tile should allocate directly from the
/// dedicated `L0` pool quota (under pressure/over-budget OR proactively from `>= 2 GiB` local VRAM).
/// Evaluates `host_headroom_ok` lazily so host-RAM queries and locks are skipped whenever any
/// cheaper condition already disqualifies Direct-L0.
#[inline]
pub(super) fn should_try_direct_l0_mirror(
    wait: bool,
    l0_migrate_enabled: bool,
    is_asked: bool,
    local_pressure_or_over: bool,
    local_usage_bytes: Option<u64>,
    gpu_written_or_pinned: bool,
    host_headroom_ok: impl FnOnce() -> bool,
) -> bool {
    !wait
        && l0_migrate_enabled
        && is_asked
        && (local_pressure_or_over
            || local_usage_bytes.is_some_and(|u| u >= SPARSE_DIRECT_L0_PROACTIVE_LOCAL_BYTES))
        && !gpu_written_or_pinned
        && host_headroom_ok()
}

impl State {
    /// Window tile `w` shows CPU tile `c` (with video memory or not yet).
    pub(super) fn link_mirror(&mut self, w: usize, c: usize) {
        self.mirror_src.insert(w, c);
        self.link_epoch += 1;
        self.mirror_link_epoch.insert(w, self.link_epoch);
        let over = self.mirrors.entry(c).or_default();
        over.push(w);
        if over.len() == 1 {
            early_add(&mut self.src_runs, c, c + TILE);
            // (before the CPU tile's pages are asked about: a decommit or move from here on sees it)
            lock_sources(self.sources).add_run(c, c + TILE);
            MAPPED_GEN.fetch_add(1, Ordering::Release);
        }
    }

    /// Window tile `w` shows no CPU tile any more (its entry in `mapped`, if any, is the caller's),
    /// and may be asked for again. False: it showed none.
    pub(super) fn unlink_mirror(&mut self, w: usize) -> bool {
        let linked = self.unlink_kept(w);
        if linked {
            forget_ask(w);
        }
        linked
    }

    /// `unlink_mirror`, the ask kept: `w` is linked again (`remap_mirrors`), or waits asked for
    /// until its GPU-view page shows something. (Forgotten, every recording thread's memory of its
    /// asks would empty at each such change, `gpu_view_demand`.)
    pub(super) fn unlink_kept(&mut self, w: usize) -> bool {
        let Some(c) = self.mirror_src.remove(&w) else { return false };
        if self.page_views.is_some() {
            self.retire_view(w);
            let pv = self.page_views.as_mut().unwrap();
            pv.again.remove(&w);
            pv.emptied.remove(&w);
            pv.emptied_since.remove(&w);
            pv.maker_refused.remove(&w);
        }
        self.link_epoch += 1;
        self.mirror_link_epoch.remove(&w);
        if let Some(over) = self.mirrors.get_mut(&c) {
            over.retain(|&x| x != w);
            if over.is_empty() {
                self.mirrors.remove(&c);
                early_remove(&mut self.src_runs, c, c + TILE);
                early_remove(&mut lock_sources(self.sources).runs, c, c + TILE);
                MAPPED_GEN.fetch_add(1, Ordering::Release);
            }
        }
        self.refused.remove(&w);
        true
    }

    /// Window tile `w` shows its CPU tile no more: its video memory is parked (unmapped before the
    /// next submit), and it may be asked for again.
    pub(super) fn drop_mirror(&mut self, w: usize) {
        self.unlink_mirror(w);
        self.park(w);
    }

    /// Evict cold LRU GPU-view mirror tiles (`e.src != 0`) when `self.mirrored > self.view_mirror_cap`,
    /// trimming down to `view_mirror_evict_target(self.view_mirror_cap)` (~87.5% of cap).
    ///
    /// Strictly preserves GPU safety:
    /// - NEVER evicts pinned (`pinned` / `pinned_at`), aliased (`aliased_tiles`), `LAZY`, or
    ///   live/leaving page-view tiles;
    /// - NEVER evicts tiles queued in `fill`/`pending`, whose initial sparse map/fill fence has not
    ///   completed (`e.not_before > sparse_done`), or created/touched in the current/immediately-prior
    ///   submit (`e.last_used_submit >= min_protected_submit`);
    /// - Unlinks the mirror and calls `forget_ask` so future `gpu_view_demand` accesses seamlessly re-map
    ///   and re-fill the tile;
    /// - Always moves evicted tiles into `self.parked` (bypassing `UCL_VIEW_KEEP`) so
    ///   `flush_parked_with` unmaps them and quarantines their pool tiles behind `self.queue` and
    ///   every active/retiring title queue before reuse or heap retirement.
    pub(super) fn evict_cold_mirrors_to_cap(&mut self, sparse_done: u64) -> usize {
        if self.view_mirror_cap == 0 || self.mirrored <= self.view_mirror_cap {
            return 0;
        }
        let target = view_mirror_evict_target(self.view_mirror_cap);
        let need = self.mirrored.saturating_sub(target);
        if need == 0 {
            return 0;
        }
        let min_protected_submit = self.diag.submits.saturating_sub(1);
        let pin_gpu_written = gpu_written_mirror_pin_enabled();
        let mut active_set: FxHashSet<usize> = FxHashSet::default();
        active_set.reserve(self.fill.len() + self.pending.len());
        active_set.extend(self.fill.iter().copied());
        active_set.extend(self.pending.iter().copied());

        let mut candidates: Vec<(u64, usize)> = self
            .mapped
            .iter()
            .filter_map(|(&w, e)| {
                if e.src == 0 || e.pool == LAZY {
                    return None;
                }
                if e.not_before > sparse_done || e.last_used_submit >= min_protected_submit {
                    return None;
                }
                if self.pinned.contains_key(&e.pool)
                    || self.pinned_at.contains_key(&(w, e.pool))
                    || self.aliased_tiles.contains_key(&e.pool)
                    || self.is_view_live_or_leaving(w)
                    || active_set.contains(&w)
                    || (pin_gpu_written && self.free.mirror_gpu_writes.is_pinned(w))
                {
                    return None;
                }
                Some((e.last_used_submit, w))
            })
            .collect();
        if candidates.is_empty() {
            return 0;
        }
        let take = need.min(candidates.len());
        if take < candidates.len() {
            candidates.select_nth_unstable(take);
            candidates.truncate(take);
        }
        let mut evicted = 0usize;
        for (_, w) in candidates {
            self.unlink_mirror(w);
            if let Some(e) = self.mapped.remove(&w) {
                while let Some(&piece) = self.to_zero.range((w, 0)..(w + TILE, 0)).next() {
                    self.to_zero.remove(&piece);
                }
                self.mirrored = self.mirrored.saturating_sub(1);
                self.parked.insert(w, e.pool);
                self.counts.given_back += 1;
                if self.diag.stats {
                    if self.diag.left_at.len() >= 1 << 20 {
                        self.diag.left_at.clear();
                    }
                    self.diag.left_at.insert(w, self.diag.submits);
                }
                evicted += 1;
            }
        }
        evicted
    }

    /// The video memory of window tile `w` over a CPU view is parked (unmapped before the next
    /// submit, unless a placed buffer uses it, or it is taken back first: `new_mirror`).
    pub(super) fn park(&mut self, w: usize) {
        if self.mapped.get(&w).is_some_and(|e| e.src != 0) {
            let e = self.mapped.remove(&w).expect("a tile over a CPU view");
            while let Some(&piece) = self.to_zero.range((w, 0)..(w + TILE, 0)).next() {
                self.to_zero.remove(&piece);
            }
            self.mirrored -= 1;
            self.give_back(w, e.pool);
        }
    }

    /// The video memory `pool` of window tile `w` over a CPU view goes back (no longer counted in
    /// `mirrored`): parked – or kept mapped there (`UCL_VIEW_KEEP`, `keep_view_tile`), to be taken
    /// back as a parked tile is (`new_mirror`).
    fn give_back(&mut self, w: usize, pool: (u32, u32)) {
        if keep_view_tile(self.diag.keep, self.mirrored + 1 + self.kept.len(), self.mirror_cap) {
            if self.diag.kept == 0 {
                crate::xlog_info!("UCL_VIEW_KEEP: tiles over CPU views keep their video memory once filled ({} tiles at most)", self.mirror_cap);
            }
            self.kept.insert(w, pool);
            self.diag.kept += 1;
        } else {
            self.parked.insert(w, pool);
            self.counts.given_back += 1;
        }
        if self.diag.stats {
            // (a tile that never comes back is not kept for ever)
            if self.diag.left_at.len() >= 1 << 20 {
                self.diag.left_at.clear();
            }
            self.diag.left_at.insert(w, self.diag.submits);
        }
    }

    /// Video memory for window tile `w` over CPU tile `src` (`holes`: its pages not committed
    /// there): taken back from `parked` / `kept` (cleared; it is held already, so past
    /// `mirror_cap` too: a kept tile refused stayed mapped there with old bytes), or a tile of a
    /// pool (cleared when it was used before), mapped with the next flush; all of it goes up at
    /// the next submit (`fill`). `force`: past `mirror_cap` too (it counts all the same), for a
    /// placed buffer's tile: the buffer maps its tiles once, and video memory the window tile got
    /// later would not be the buffer's. False: past `mirror_cap` (logged at powers of two) or no
    /// video memory (now or a moment ago, `no_memory`): `w` is in `refused` then (counted once).
    /// Acquire a pool tile for GPU-view tile `w` without inserting it into `mapped` or unmapping
    /// any live view yet (`new_mirror` / `buffer_tiles`).
    pub(super) unsafe fn take_mirror_tile(&mut self, w: usize, force: MirrorForce) -> Option<MirrorTileChoice> {
        if !self.tile_open(w) {
            if !self.in_live_or_again(w) && self.refused.insert(w) {
                self.counts.refused += 1;
            }
            return None;
        }
        let reuse_existing = self
            .parked
            .get(&w)
            .or_else(|| self.kept.get(&w))
            .copied()
            .filter(|&tile| !alias_has_other_holder(&self.aliased_tiles, w, tile));
        if let Some(tile) = reuse_existing {
            self.parked.remove(&w);
            self.kept.remove(&w);
            self.forget_tile_phys_home(tile);
            return Some(MirrorTileChoice::Reuse(tile));
        }
        // (`UCL_VIEW_KEEP`: the tiles kept hold video memory too)
        let held = self.mirrored + if self.diag.keep { self.kept.len() } else { 0 };
        let at_cap = matches!(force, MirrorForce::Asked) && held >= self.mirror_cap;
        if at_cap && self.diag.keep && !self.kept.is_empty() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::xlog_warn!("UCL_VIEW_KEEP: {} tiles kept and {} with video memory reach the cap of {} (UCL_MIRROR_MB) – tiles are refused from here on, and read zeros", self.kept.len(), self.mirrored, self.mirror_cap));
        }
        // (a moment after a heap could not be made, only tiles at hand: parked ones and those
        // still quarantined or cooling are not)
        self.drain_quarantined();
        let at_hand = !self.free.is_empty()
            || cooled_with(
                &self.cooling,
                std::time::Instant::now(),
                effective_cool(super::super::vram::local_pressure_active()),
            )
            || !self.retired.is_empty();
        let wait = mirror_tile_must_wait(force, at_cap, self.short_of_memory(), at_hand);
        let try_direct_l0 = should_try_direct_l0_mirror(
            wait,
            sparse_l0_migrate_enabled(),
            matches!(force, MirrorForce::Asked),
            super::super::vram::local_pressure_active()
                || super::super::vram::local_over_budget_active(),
            super::super::vram::cached_local_usage_bytes(),
            self.free.mirror_gpu_writes.is_gpu_written_or_pinned(w),
            || self.l0_host_headroom_ok(),
        );
        let got = if wait {
            None
        } else if try_direct_l0 {
            if let Some((tile, reused)) = self.take_l0_tile_for_mirror(true) {
                self.free.direct_l0_mirror_tiles += 1;
                crate::ram_telemetry::note_l0_spill_bytes(TILE as u64);
                Some((tile, reused))
            } else {
                self.take_tile()
            }
        } else {
            self.take_tile()
        };
        let Some((tile, reused)) = got else {
            if !wait {
                self.no_memory = Some(std::time::Instant::now());
            }
            // A tile in `live` or `again` already has memory or will be retried as a view; only a
            // tile with no live/again state (including one only in `leaving`) enters `refused`.
            if !self.in_live_or_again(w) && self.refused.insert(w) {
                self.counts.refused += 1;
                let n = self.counts.refused;
                if at_cap && n.is_power_of_two() {
                    crate::xlog_warn!("sparse: {n} GPU-view tiles left without video memory (UCL_MIRROR_MB) – the GPU reads zeros there");
                }
            }
            return None;
        };
        Some(MirrorTileChoice::Fresh { tile, reused })
    }

    /// Install a previously acquired pool tile (`choice`) for GPU-view tile `w` over `src`.
    pub(super) unsafe fn put_mirror_tile(&mut self, w: usize, src: usize, holes: u16, choice: MirrorTileChoice) {
        if let Some(pv) = self.page_views.as_mut() {
            if let Some(since) = pv.emptied_since.remove(&w) {
                let us = since.elapsed().as_micros() as u64;
                pv.counts.max_empty_us = pv.counts.max_empty_us.max(us);
            }
            if src != no_source()
                && self
                    .mirrors
                    .get(&src)
                    .is_some_and(|ws| ws.iter().any(|&w2| w2 != w && pv.live.contains_key(&w2)))
            {
                pv.counts.mixed += 1;
            }
        }
        match choice {
            MirrorTileChoice::Reuse(tile) => {
                let entry = TileEntry { src, gen: next_gen(), not_before: self.value + 1, last_used_submit: self.diag.submits, ..TileEntry::with_holes(tile, holes) };
                self.insert_tile(w, entry);
                self.to_zero.insert((w, TILE));
            }
            MirrorTileChoice::Fresh { tile, reused } => {
                if let Some(old_tile) = self.parked.remove(&w).or_else(|| self.kept.remove(&w)) {
                    alias_remove_holder(&mut self.aliased_tiles, w, old_tile);
                }
                let entry = TileEntry { src, gen: next_gen(), not_before: self.value + 1, last_used_submit: self.diag.submits, ..TileEntry::with_holes(tile, holes) };
                self.insert_tile(w, entry);
                if reused {
                    self.to_zero.insert((w, TILE));
                }
                self.pending.push(w);
            }
        }
        self.refused.remove(&w);
        self.fill.push(w);
        self.mirrored += 1;
        self.counts.peak = self.counts.peak.max(self.mirrored);
        if self.diag.stats {
            if let Some(at) = self.diag.left_at.remove(&w) {
                self.diag.back[back_bucket(self.diag.submits - at)] += 1;
                self.diag.back_bytes += ((PAGES_PER_TILE - holes.count_ones() as usize) * PAGE) as u64;
            }
        }
    }

    pub(super) unsafe fn new_mirror(&mut self, w: usize, src: usize, holes: u16, force: MirrorForce) -> bool {
        let Some(choice) = self.take_mirror_tile(w, force) else {
            return false;
        };
        self.put_mirror_tile(w, src, holes, choice);
        true
    }

    /// A tile over a CPU view found no video memory a moment ago (`no_memory`, 1 s)
    pub(super) fn short_of_memory(&self) -> bool {
        self.no_memory.is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(1))
    }

    /// Tiles refused (`refused`) wait for video memory again (`later`) once there is room, as
    /// many as there is room for and `MIRROR_ASKS_MAX` at most: what their CPU view held goes up
    /// then (written once before, it may never be written again). One no longer linked or with
    /// video memory leaves `refused`.
    pub(super) unsafe fn retry_refused(&mut self) {
        if self.refused.is_empty() || self.mirrored >= self.mirror_cap || self.short_of_memory() {
            return;
        }
        let room = (self.mirror_cap - self.mirrored).min(MIRROR_ASKS_MAX);
        let mut take: Vec<(usize, usize)> = Vec::new();
        let mut gone: Vec<usize> = Vec::new();
        for &w in &self.refused {
            if take.len() == room {
                break;
            }
            match self.mirror_src.get(&w) {
                Some(&c) if !self.mapped.contains_key(&w) && !self.in_live_or_again(w) => take.push((w, c)),
                _ => gone.push(w),
            }
        }
        for w in gone {
            self.refused.remove(&w);
        }
        // (in the order of their CPU tiles: a query for each region of them)
        take.sort_unstable_by_key(|t| t.1);
        self.later.extend(take);
    }

    /// At the top of a submit: tiles shown over their CPU views get video memory and are filled
    /// from them (`fill_later`), the committed pages of `fill_pages` at most (a burst of asks
    /// hashed up to 256 MiB and pushed it through the staging ring with the state's lock held,
    /// on the title's submitting thread). The tiles waiting from submits before go first, in
    /// their order; then the tiles refused before, when there is room again (`retry_refused`);
    /// then the tiles asked for since (`take_asks`).
    pub(super) unsafe fn map_mirrors_with_uma(
        &mut self,
        wait_budget: &mut std::time::Duration,
        uma: Option<&crate::gpu::uma::Uma>,
    ) {
        let mut budget = self.fill_pages;
        if self.later.is_empty() {
            self.retry_refused();
        }
        loop {
            self.fill_later_with_uma(&mut budget, wait_budget, uma);
            if budget == 0 || !self.later.is_empty() || self.asks.is_empty() {
                return;
            }
            self.take_asks();
        }
    }

    #[cfg(test)]
    pub(super) unsafe fn map_mirrors(&mut self) {
        let mut wait_budget = view_show_wait_limit();
        self.map_mirrors_with_uma(&mut wait_budget, None);
    }

    /// The tiles waiting in `later` (linked, oldest first) get page views (when enabled) or pool
    /// tiles while `budget` (committed pages) lasts; one whose CPU tile has no committed page
    /// leaves it (and `refused`: a write there gives it memory, `mirror_writes`). Views made here
    /// charge `budget` like fills; a late tile goes to `again`, tries a pool tile, and if none is
    /// available stays in `again` + `emptied` (not `refused`).
    unsafe fn fill_later_with_uma(
        &mut self,
        budget: &mut usize,
        wait_budget: &mut std::time::Duration,
        uma: Option<&crate::gpu::uma::Uma>,
    ) {
        /// tiles asked about at a time
        const BATCH: usize = 256;
        while *budget > 0 && !self.later.is_empty() {
            let batch: Vec<(usize, usize)> = self.later.iter().take(BATCH).copied().collect();
            let holes = self.holes_now(&batch.iter().map(|b| b.1).collect::<Vec<_>>());
            if self.page_views.is_none() {
                let mut done = 0;
                for (&(w, c), h) in batch.iter().zip(holes) {
                    if *budget == 0 {
                        break;
                    }
                    done += 1;
                    if self.mirror_src.get(&w) != Some(&c) || self.mapped.contains_key(&w) || self.in_live_or_again(w) {
                        continue;
                    }
                    if h == 0xFFFF {
                        self.refused.remove(&w);
                    } else if self.new_mirror(w, c, h, MirrorForce::Asked) {
                        *budget = budget.saturating_sub(PAGES_PER_TILE - h.count_ones() as usize);
                    }
                }
                self.later.drain(..done);
                if done < batch.len() {
                    return;
                }
                continue;
            }

            let mut planned_budget = *budget;
            let mut done = 0usize;
            let mut cands: Vec<(usize, usize, u16)> = Vec::new();
            let mut seen_w: FxHashSet<usize> = FxHashSet::default();
            for (&(w, c), h) in batch.iter().zip(holes) {
                if planned_budget == 0 {
                    break;
                }
                done += 1;
                if self.mirror_src.get(&w) != Some(&c)
                    || self.mapped.contains_key(&w)
                    || self.in_live_or_again(w)
                    || !seen_w.insert(w)
                {
                    continue;
                }
                if h == 0xFFFF {
                    self.refused.remove(&w);
                    continue;
                }
                let cost = PAGES_PER_TILE - h.count_ones() as usize;
                planned_budget = planned_budget.saturating_sub(cost);
                cands.push((w, c, h));
            }
            self.later.drain(..done);

            if !cands.is_empty() {
                let outcomes = self.show_pages_with_uma(&cands, wait_budget, uma);
                for ((w, c, h), outcome) in cands.into_iter().zip(outcomes) {
                    let cost = PAGES_PER_TILE - h.count_ones() as usize;
                    match outcome {
                        ShowOutcome::Shown => {
                            *budget = budget.saturating_sub(cost);
                        }
                        ShowOutcome::Late => {
                            self.page_views.as_mut().unwrap().again.insert(w);
                            if self.new_mirror(w, c, h, MirrorForce::Asked) {
                                *budget = budget.saturating_sub(cost);
                            } else {
                                let pv = self.page_views.as_mut().unwrap();
                                pv.again.insert(w);
                                pv.mark_emptied(w, std::time::Instant::now());
                            }
                        }
                        ShowOutcome::Refused(_) => {
                            if self.new_mirror(w, c, h, MirrorForce::Asked) {
                                *budget = budget.saturating_sub(cost);
                            }
                        }
                    }
                }
            }
        }
    }

    /// The tiles asked for (`asks`, `MIRROR_ASKS_MAX` at most at a time) linked over their CPU
    /// views, to wait for their video memory in `later`: a tile of a sparse window in a GPU view
    /// gets it unless its CPU tile has no committed page (it waits in `mirrors` for the CPU to
    /// write there). Others are left out, and may be asked for again.
    pub(super) unsafe fn take_asks(&mut self) {
        if self.asks.is_empty() {
            return;
        }
        let n = self.asks.len().min(MIRROR_ASKS_MAX);
        let mut asks: Vec<usize> = self.asks.drain(..n).collect();
        asks.sort_unstable();
        asks.dedup();
        let mut want: Vec<(usize, usize)> = Vec::new();
        let uma = crate::gpu::uma::existing();
        for g in asks {
            if self.mirror_src.contains_key(&g) {
                continue;
            }
            let under = if !self.mapped.contains_key(&g) && self.window_index(g).is_some() { tile_shows(g) } else { Under::NoView };
            if let Some((u, k)) = uma.and_then(|u| Some((u, u.window_of(g).filter(|&k| u.is_view_window(k))?))) {
                // (`NoView` is also a tile past the cap or in a window with no buffer: look again)
                let shown = if under == Under::NoView { tile_shows(g) } else { under };
                if matches!(shown, Under::Cpu(_)) {
                    VIEW_DEMAND.note(k, g - u.window(k).0, u.buffer_size(k));
                }
            }
            match under {
                Under::Cpu(c) => want.push((g, c)),
                // (it stays asked for: a page mapped there later links it, `remapped`)
                Under::Nothing => {}
                // (not counted: an address left out at every submit would empty every thread's
                // memory of its asks at every submit; a pair made later changes the views)
                Under::NoView => {
                    MIRROR_ASKED.remove(g);
                }
            }
        }
        if want.is_empty() {
            return;
        }
        #[cfg(test)]
        if let Some(f) = tests::BEFORE_LINK.with(|f| f.take()) {
            f();
        }
        // linked before their CPU tiles' pages are asked about (`holes_now`)
        for &(g, c) in &want {
            self.link_mirror(g, c);
        }
        // (a pair dropped since it was looked up: its `forget_mirrors` may have found nothing
        // linked, and the CPU tile may be given out anew; a page moved or unmapped since: link
        // again until `tile_shows` matches the registered link in `SOURCES`. Terminates because
        // each extra round requires another move of the same page under `AWAY`.)
        want.retain_mut(|(g, c)| loop {
            match tile_shows(*g) {
                Under::Cpu(now) if now == *c => break true,
                Under::Cpu(now) => {
                    self.unlink_kept(*g);
                    self.link_mirror(*g, now);
                    *c = now;
                }
                Under::Nothing => {
                    self.unlink_kept(*g);
                    break false;
                }
                Under::NoView => break !self.unlink_mirror(*g),
            }
        });
        self.later.extend(want);
    }

    /// Window tile `w`, linked over `from`, follows its page to `to` (`moved`): the link moves. With
    /// video memory and `whole` (the page's 64 KiB were copied to `to`) its entry keeps its pool
    /// tile, gen and sent hashes – nothing is cleared or filled: the known write kernelx notes at
    /// `to` has the next scan send what differs, and a copy back recorded before lands at `to`.
    /// Not `whole` (a page never used, not committed at `to`): its video memory is parked and it
    /// waits to be filled from `to` (`later`), as one with no video memory does.
    pub(super) fn retarget(&mut self, w: usize, from: usize, to: usize, whole: bool) {
        if self.mirror_src.get(&w) != Some(&from) || from == to {
            return;
        }
        // Moving the same page with its bytes (`whole`) keeps the logical binding intact, so
        // immediates recorded before the move stay valid for `to`.
        let saved_epoch = whole.then(|| self.mirror_link_epoch.get(&w).copied()).flatten();
        let had_view = self.in_live_or_again(w);
        let was_emptied = self.page_views.as_ref().is_some_and(|pv| pv.emptied.contains(&w));
        self.unlink_kept(w);
        self.link_mirror(w, to);
        if let Some(epoch) = saved_epoch {
            self.mirror_link_epoch.insert(w, epoch);
        }
        VIEW_TILES[1].fetch_add(1, Ordering::Relaxed);
        if had_view && whole {
            if let Some(pv) = self.page_views.as_mut() {
                pv.again.insert(w);
                if was_emptied {
                    pv.mark_emptied(w, std::time::Instant::now());
                }
            }
            return;
        }
        match self.mapped.get_mut(&w).filter(|e| e.src == from) {
            Some(e) if whole => {
                e.src = to;
                e.holes = 0;
                e.last_used_submit = self.diag.submits;
                e.bump_sent_rev();
            }
            Some(_) => {
                self.free.mirror_gpu_writes.retire_tile(w);
                self.park(w);
                self.later.push_back((w, to));
            }
            None => {
                if !whole {
                    self.free.mirror_gpu_writes.retire_tile(w);
                }
                self.later.push_back((w, to));
            }
        }
    }

    /// The tiles whose GPU-view page the queue's page mappings changed (`remaps`, from `remapped`;
    /// `MIRROR_ASKS_MAX` at most a submit) are linked to what they show now: video memory over a
    /// place is cleared and filled from its committed pages (`fill_later`, before the asks), one
    /// that shows nothing is given back – but a placed buffer's, which keeps its video memory
    /// cleared over `no_source` – and stays asked for. Called after the finished copies back land
    /// (a copy back recorded for the old link finds a new gen) and before `map_mirrors`.
    /// The tiles this submit writes single values into (`imm_due`) are looked at in any case: one
    /// still over the page it showed before would lose the value when its turn comes.
    pub(super) unsafe fn remap_mirrors(&mut self) {
        if self.remaps.is_empty() && self.imm_due.is_empty() {
            return;
        }
        let n = self.remaps.len().min(MIRROR_ASKS_MAX);
        let mut tiles: Vec<usize> = self.remaps.drain(..n).collect();
        if !self.imm_due.is_empty() {
            self.remaps.retain(|w| !self.imm_due.contains(w));
            // (one nothing was linked for yet is `give_imm_tiles`' to link)
            let known = |w: &&usize| self.mirror_src.contains_key(w) || self.mapped.contains_key(w);
            tiles.extend(self.imm_due.iter().filter(known));
        }
        tiles.sort_unstable();
        tiles.dedup();
        let budget_active = super::super::vram::local_budget_enabled();
        let mut allow_new_heap = true;
        for g in tiles {
            // (a tile of the window's own is not a view's)
            if self.mapped.get(&g).is_some_and(|e| e.src == 0) {
                continue;
            }
            let now = tile_shows(g);
            let linked = self.mirror_src.get(&g).copied();
            match now {
                Under::Cpu(c) if linked == Some(c) => continue,
                Under::Nothing if linked.is_none_or(|l| l == no_source()) => continue,
                _ => {}
            }
            let pinned = self.mapped.get(&g).is_some_and(|e| self.pinned.contains_key(&e.pool));
            let had_view = self.in_live_or_again(g);
            self.free.mirror_gpu_writes.retire_tile(g);
            self.unlink_kept(g);
            self.park(g);
            if pinned {
                // (a kept tile must not keep the bytes it showed)
                self.to_zero.insert((g, TILE));
            }
            match now {
                Under::Cpu(mut c) if self.window_index(g).is_some() => {
                    #[cfg(test)]
                    if let Some(f) = tests::BEFORE_REMAP_LINK.with(|f| f.take()) {
                        f();
                    }
                    self.link_mirror(g, c);
                    // Re-check `tile_shows` after `link_mirror` (looping on back-to-back moves;
                    // each extra round needs another move of the same page under `AWAY`, so it
                    // terminates) so an unshown page move that published under `SOURCES` before
                    // `link_mirror` cannot leave `g` linked to the old place.
                    let settled = loop {
                        match tile_shows(g) {
                            Under::Cpu(now2) if now2 == c => break Under::Cpu(c),
                            Under::Cpu(now2) => {
                                self.unlink_kept(g);
                                self.link_mirror(g, now2);
                                c = now2;
                            }
                            other => break other,
                        }
                    };
                    match settled {
                        Under::Cpu(final_c) => {
                            if had_view {
                                if let Some(pv) = self.page_views.as_mut() {
                                    pv.again.insert(g);
                                }
                            } else {
                                // (it was shown: before the older asks)
                                self.later.push_front((g, final_c));
                            }
                            VIEW_TILES[0].fetch_add(1, Ordering::Relaxed);
                        }
                        Under::Nothing => {
                            self.unlink_kept(g);
                            if pinned && no_source() != 0 {
                                self.link_mirror(g, no_source());
                                if !self.new_mirror(g, no_source(), 0xFFFF, batch_mirror_force(budget_active, allow_new_heap)) {
                                    allow_new_heap = false;
                                }
                            }
                            VIEW_TILES[0].fetch_add(1, Ordering::Relaxed);
                        }
                        Under::NoView => {
                            let _ = self.unlink_mirror(g);
                        }
                    }
                }
                Under::Nothing => {
                    if pinned && no_source() != 0 {
                        self.link_mirror(g, no_source());
                        if !self.new_mirror(g, no_source(), 0xFFFF, batch_mirror_force(budget_active, allow_new_heap)) {
                            allow_new_heap = false;
                        }
                    }
                    VIEW_TILES[0].fetch_add(1, Ordering::Relaxed);
                }
                _ => forget_ask(g),
            }
        }
    }

    /// The hole masks of CPU tiles `tiles` (`source_holes`), with the pages of decommits under way
    /// as holes too (`Sources::freeing`): Windows has them still, and frees them while the submit
    /// reads them. Asked once the tiles are linked (`link_mirror`): a decommit that begins after
    /// this finds them and tells the state before Windows frees anything; one that began before
    /// is in the list read here.
    pub(super) unsafe fn holes_now(&self, tiles: &[usize]) -> Vec<u16> {
        let freeing = lock_sources(self.sources).freeing.clone();
        let mut holes = source_holes(tiles);
        for &(a, end) in &freeing {
            for (h, &t) in holes.iter_mut().zip(tiles) {
                let (lo, hi) = (a.max(t), end.min(t + TILE));
                if lo < hi {
                    *h |= ((1u32 << ((hi - t) / PAGE)) - (1u32 << ((lo - t) / PAGE))) as u16;
                }
            }
        }
        holes
    }

    /// Before a submit, the CPU pages written (`dirty`, `page` bytes each) that tiles show: a tile
    /// over one with no video memory gets it now (its CPU tile had no committed page, gave its
    /// memory back, or was refused), and a written page that was a hole there is asked about
    /// again: committed since (a page of the CPU view committed lazily, on its first write), it is
    /// one no more. Every `mapped` insert of a submit is made here, before pointers into the
    /// entries are taken.
    pub(super) unsafe fn mirror_writes_with_uma(
        &mut self,
        dirty: &[usize],
        page: usize,
        wait_budget: &mut std::time::Duration,
        uma: Option<&crate::gpu::uma::Uma>,
    ) {
        if self.mirrors.is_empty() {
            return;
        }
        // CPU tiles written that tiles show, and the pages written there
        let mut written: Vec<(usize, u16)> = Vec::new();
        for &a in dirty {
            let mut x = a & !(PAGE - 1);
            while x < a + page {
                let t = x & !(TILE - 1);
                if self.mirrors.contains_key(&t) {
                    let bit = 1u16 << ((x - t) / PAGE);
                    match written.last_mut() {
                        Some(l) if l.0 == t => l.1 |= bit,
                        _ => written.push((t, bit)),
                    }
                }
                x += PAGE;
            }
        }
        // (tile over it, CPU tile, holes written – None: the tile has no video memory)
        let mut ask: Vec<(usize, usize, Option<u16>)> = Vec::new();
        // (a tile refused is not asked about while there is no room or memory for a pool tile,
        // unless direct page views are active and the maker has not already refused this page)
        let waiting = self.mirrored >= self.mirror_cap || self.short_of_memory();
        let views_possible = self.page_views.as_ref().is_some_and(|pv| !pv.stopped);
        let now_submit = self.diag.submits;
        for &(t, bits) in &written {
            for &w in &self.mirrors[&t] {
                if let Some(e) = self.mapped.get_mut(&w) {
                    if e.src == t {
                        e.last_used_submit = now_submit;
                        if e.holes & bits != 0 {
                            ask.push((w, t, Some(e.holes & bits)));
                        }
                    }
                } else if waiting && self.refused.contains(&w) {
                    if views_possible
                        && self.page_views.as_ref().is_none_or(|pv| pv.maker_refused.get(&w) != Some(&t))
                    {
                        ask.push((w, t, None));
                    }
                } else if !self.in_live_or_again(w) {
                    ask.push((w, t, None));
                }
            }
        }
        if ask.is_empty() {
            return;
        }
        let now = self.holes_now(&ask.iter().map(|a| a.1).collect::<Vec<_>>());
        let mut view_cands: Vec<(usize, usize, u16)> = Vec::new();
        for (&(w, t, holes), h) in ask.iter().zip(now) {
            match holes {
                Some(bits) => {
                    self.counts.rechecks += bits.count_ones() as u64;
                    let committed = bits & !h;
                    if let Some(e) = self.mapped.get_mut(&w) {
                        if committed != 0 {
                            e.holes &= !committed;
                            for i in 0..PAGES_PER_TILE {
                                if committed & (1u16 << i) != 0 {
                                    e.sent[i] = None;
                                }
                            }
                            e.bump_sent_rev();
                        }
                    }
                }
                None if h != 0xFFFF && !self.mapped.contains_key(&w) => {
                    if self.page_views.is_some() {
                        if !(waiting && self.refused.contains(&w)) || h == 0 {
                            view_cands.push((w, t, h));
                        }
                    } else {
                        self.new_mirror(w, t, h, MirrorForce::Asked);
                    }
                }
                None => {}
            }
        }
        if !view_cands.is_empty() {
            let outcomes = self.show_pages_with_uma(&view_cands, wait_budget, uma);
            for ((w, t, h), outcome) in view_cands.into_iter().zip(outcomes) {
                match outcome {
                    ShowOutcome::Shown => {}
                    ShowOutcome::Late => {
                        self.page_views.as_mut().unwrap().again.insert(w);
                        if !self.new_mirror(w, t, h, MirrorForce::Asked) {
                            let pv = self.page_views.as_mut().unwrap();
                            pv.again.insert(w);
                            pv.mark_emptied(w, std::time::Instant::now());
                        }
                    }
                    ShowOutcome::Refused(_) => {
                        let _ = self.new_mirror(w, t, h, MirrorForce::Asked);
                    }
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) unsafe fn mirror_writes(&mut self, dirty: &[usize], page: usize) {
        let mut wait_budget = view_show_wait_limit();
        self.mirror_writes_with_uma(dirty, page, &mut wait_budget, None);
    }

    /// The CPU tiles of `mirrors` that `[a, end)` touches (by `src_runs`).
    fn src_tiles_in(&self, a: usize, end: usize) -> Vec<usize> {
        let a0 = a & !(TILE - 1);
        let mut out = Vec::new();
        let before = self.src_runs.range(..a0).next_back().map(|(&s, &e)| (s, e));
        for (s, e) in before.into_iter().chain(self.src_runs.range(a0..end).map(|(&s, &e)| (s, e))) {
            let mut t = s.max(a0);
            while t < e.min(end) {
                out.push(t);
                t += TILE;
            }
        }
        out
    }

    /// `source_decommitted` with the state locked: the pieces of the tiles over `[a, a + n)` get
    /// holes (`decommit_tiles`); a tile all holes is parked, and stays in `mirrors` (a commit and
    /// write there gives it video memory again).
    pub(super) unsafe fn source_decommitted_in(&mut self, a: usize, n: usize) {
        let end = a.saturating_add(n);
        for t in self.src_tiles_in(a, end) {
            let (lo, hi) = (a.max(t), end.min(t + TILE));
            let whole_tile = lo == t && hi == t + TILE;
            let over = self.mirrors.get(&t).cloned().unwrap_or_default();
            for w in over {
                // A whole-tile decommit invalidates the binding of every GPU-view tile over `t`
                // (mapped or refused) even though `mirror_src` stays; a partial decommit leaves
                // neighbouring pages' immediates valid.
                if whole_tile {
                    self.free.mirror_gpu_writes.retire_tile(w);
                    self.link_epoch += 1;
                    self.mirror_link_epoch.insert(w, self.link_epoch);
                    self.refused.remove(&w);
                    if self.page_views.is_some() {
                        self.retire_view(w);
                        let pv = self.page_views.as_mut().unwrap();
                        pv.again.remove(&w);
                        pv.emptied.remove(&w);
                        pv.emptied_since.remove(&w);
                        pv.maker_refused.remove(&w);
                    }
                } else if self.page_views.as_ref().is_some_and(|pv| pv.live.contains_key(&w)) {
                    // Partial decommit of a live view: retire it into `leaving` + `again` while
                    // keeping the link so the next submit replaces it with a holed pool tile.
                    self.retire_view(w);
                    self.page_views.as_mut().unwrap().again.insert(w);
                }
                let Some(pool) = self.mapped.get(&w).filter(|e| e.src == t).map(|e| e.pool) else { continue };
                if !decommit_tiles(&mut self.mapped, &self.pinned, &mut Vec::new(), &mut self.to_zero, w + (lo - t), hi - lo).is_empty() {
                    self.mirrored -= 1;
                    self.give_back(w, pool);
                }
            }
        }
        if self.parked.len() >= effective_parked_max(super::super::vram::local_pressure_active())
            && self.flush_parked()
        {
            self.retire_free_pools();
        }
    }

    /// `forget_mirrors` with the state locked (`[a, end)`)
    pub(super) unsafe fn forget_mirrors_in(&mut self, a: usize, end: usize) {
        let touches = |x: usize| x < end && x + TILE > a;
        let gone: Vec<usize> = self.mirror_src.iter().filter(|&(&w, &c)| touches(w) || touches(c)).map(|(&w, _)| w).collect();
        for w in gone {
            self.free.mirror_gpu_writes.retire_tile(w);
            self.drop_mirror(w);
        }
        self.free.mirror_gpu_writes.retire_range(a, end);
        self.asks.retain(|&w| {
            let keep = !touches(w) && !mirror_source_tile(w).is_some_and(touches);
            if !keep {
                forget_ask(w);
            }
            keep
        });
        {
            let mut rq = self.readbacks.lock().unwrap();
            if !rq.untracked_write_min_epoch.is_empty() {
                rq.untracked_write_min_epoch.retain(|&w, _| !touches(w));
            }
        }
        if self.parked.len() >= effective_parked_max(super::super::vram::local_pressure_active())
            && self.flush_parked()
        {
            self.retire_free_pools();
        }
    }
}

impl State {
    /// `mapped_ranges` of this state
    pub(super) fn watched_ranges(&self) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = self.runs.iter().chain(self.src_runs.iter()).map(|(&a, &b)| (a, b)).collect();
        if !self.src_runs.is_empty() {
            out.sort_unstable();
        }
        out
    }
}

/// The sparse windows' tiles listed (with video memory, or to get it at their first use,
/// `LAZY`) as sorted (start, end) runs, and the CPU memory
/// tiles of GPU views show (never the views' own addresses): where a CPU write has to reach the
/// GPU.
pub fn mapped_ranges() -> Vec<(usize, usize)> {
    let t0 = super::super::write_watch_stats::deep().then(std::time::Instant::now);
    let g = lock_for_submit();
    let _held = holding(Holder::Ranges);
    if let Some(t0) = t0 {
        HELD.add(HELD_RANGES_WAIT, t0.elapsed().as_micros() as u64);
    }
    let Some(s) = g.as_ref() else { return Vec::new() };
    s.watched_ranges()
}

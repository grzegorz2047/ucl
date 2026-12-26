//! Lists that name a buffer some of whose tiles have no memory yet (`submit::OwedBuffer`), or have
//! the GPU write a single value into a tile that has none: such a list is held back until they
//! have. What it wrote there would be lost for good, in the zeros all such tiles share, and what
//! it read there would be those zeros. Only for windows mapped in
//! parts (`view_parts`), where a tile may lack memory although there is some.
use super::*;

/// What needs memory before each list may run: buffers, as resources by address, or tiles.
#[derive(Default)]
pub(super) struct Uses {
    lists: Mutex<FxHashMap<usize, Vec<usize>>>,
    count: AtomicUsize,
}

impl Uses {
    fn change(&self, f: impl FnOnce(&mut FxHashMap<usize, Vec<usize>>)) {
        let mut g = self.lists.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut g);
        self.count.store(g.len(), Ordering::Release);
    }

    fn none(&self) -> bool {
        self.count.load(Ordering::Acquire) == 0
    }

    pub(super) fn note(&self, list: usize, res: usize) {
        self.change(|m| {
            let of = m.entry(list).or_default();
            if !of.contains(&res) {
                of.push(res);
            }
        });
    }

    /// `list` runs `bundle`.
    pub(super) fn bundle(&self, list: usize, bundle: usize) {
        for res in self.of([bundle]) {
            self.note(list, res);
        }
    }

    /// `list` is recorded anew.
    pub(super) fn forget(&self, list: usize) {
        if !self.none() {
            self.change(|m| drop(m.remove(&list)));
        }
    }

    pub(super) fn of(&self, lists: impl IntoIterator<Item = usize>) -> Vec<usize> {
        if self.none() {
            return Vec::new();
        }
        let g = self.lists.lock().unwrap_or_else(|e| e.into_inner());
        let mut all: Vec<usize> = lists.into_iter().filter_map(|l| g.get(&l)).flatten().copied().collect();
        all.sort_unstable();
        all.dedup();
        all
    }
}

static USES: std::sync::LazyLock<Uses> = std::sync::LazyLock::new(Uses::default);
static TILES: std::sync::LazyLock<Uses> = std::sync::LazyLock::new(Uses::default);

#[cfg(test)]
thread_local! {
    /// The (list, buffer) pairs this thread's commands named, with parts or without.
    pub(in crate::hle::d3d12x) static NAMED: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `list` reads or writes buffer `res` (the resource the title has) with a command of its own.
pub(in crate::hle::d3d12x) fn note_buffer_use(list: usize, res: usize) {
    #[cfg(test)]
    NAMED.with(|n| n.borrow_mut().push((list, res)));
    if has_owed_buffers() && super::super::view_parts::global().is_some() && OWED_BUFFERS.lock().unwrap().contains_key(&res) {
        USES.note(list, res);
    }
}

pub(in crate::hle::d3d12x) fn note_bundle_uses(list: usize, bundle: usize) {
    USES.bundle(list, bundle);
    TILES.bundle(list, bundle);
}

pub(in crate::hle::d3d12x) fn forget_buffer_uses(list: usize) {
    USES.forget(list);
    TILES.forget(list);
}

/// `list` has the GPU write `len` bytes at `va`, an immediate or a timestamp, by the window's own
/// address: its tiles are not a buffer's, and get theirs from `State::give_imm_tiles`. To be called
/// with no lock held, before the address is looked up: it waits for the part of the window.
pub(in crate::hle::d3d12x) fn note_tile_write(list: usize, va: u64, len: u64) {
    let Some(parts) = super::super::view_parts::global().filter(|_| super::super::gpu_view_demand::is_view(va)) else { return };
    // (without its part the command would have no address to write to, and be left out)
    if !wait_in(|| !parts.ensure(va as usize, len as usize), std::time::Instant::now() + LONGEST, || ()) {
        super::super::real::stop_before_submission("no memory for the part of a window that a list writes a value into");
    }
    if imm_naming_enabled() {
        note_imm_tiles(va as usize, len as usize);
    }
    let first = va as usize & !(TILE - 1);
    for w in (first..va as usize + len as usize).step_by(TILE) {
        TILES.note(list, w);
    }
}

/// How many tiles are kept for such writes when there is no other memory: 1 MiB.
pub(super) const IMM_RESERVE: usize = 16;

impl State {
    /// Memory for tile `w`, which the GPU writes a single value into: a pool tile, or one kept for
    /// this. Never the zeros others share.
    pub(super) unsafe fn imm_tile(&mut self, w: usize, src: usize, holes: u16, force: MirrorForce) -> bool {
        if self.new_mirror(w, src, holes, force) {
            return true;
        }
        if self.parts.is_none() || !self.tile_open(w) {
            return false;
        }
        let Some(tile) = self.imm_reserve.pop() else { return false };
        self.put_mirror_tile(w, src, holes, MirrorTileChoice::Fresh { tile, reused: true });
        true
    }

    /// Link view tile `w`, which nothing asked for yet, to what it shows now, or to nothing of the
    /// title's: the zeros others share are not to be written there either. None: no view's. 0: there
    /// is no such empty source, and it stays unlinked (a link to 0 means the window's own tile).
    /// It counts as asked for from here on: who asks later finds it linked (`take_asks`), so a page
    /// mapped there since has to reach it (`remapped`), and its bytes too (`later`).
    fn link_shown(&mut self, w: usize) -> Option<usize> {
        self.window_index(w)?;
        // (before the page is looked at: one mapped from here on is told)
        MIRROR_ASKED.insert(w, ());
        // (linked, then looked at again: the page may have moved in between, `take_asks`)
        loop {
            let now = match tile_shows(w) {
                Under::Cpu(c) => c,
                Under::Nothing if no_source() == 0 => {
                    self.unlink_kept(w);
                    return Some(0);
                }
                Under::Nothing => no_source(),
                Under::NoView => {
                    self.unlink_kept(w);
                    forget_ask(w);
                    return None;
                }
            };
            if self.mirror_src.get(&w) == Some(&now) {
                self.later.push_back((w, now));
                return Some(now);
            }
            self.unlink_kept(w);
            self.link_mirror(w, now);
        }
    }

    /// Give each of `tiles` memory of its own, whether or not its turn to be filled has come.
    /// False: one has none. (One over a page it no longer shows is `remap_mirrors`' to change.)
    pub(super) unsafe fn give_imm_tiles(&mut self, tiles: &[usize]) -> bool {
        let mut all = true;
        for &w in tiles {
            if let Some(e) = self.mapped.get_mut(&w).filter(|e| e.pool != LAZY) {
                // (not to be evicted before the list runs)
                e.last_used_submit = self.diag.submits;
                continue;
            }
            let Some(src) = self.mirror_src.get(&w).copied().or_else(|| self.link_shown(w)) else { continue };
            if src == 0 {
                all = false;
                continue;
            }
            let holes = self.holes_now(&[src])[0];
            let force = MirrorForce::Owed { allow_new_heap: !self.short_of_memory() };
            all &= self.imm_tile(w, src, holes, force);
        }
        all
    }

    /// Fill up the tiles kept for `imm_tile` while there is memory.
    pub(super) unsafe fn fill_imm_reserve(&mut self) {
        if self.parts.is_none() {
            return;
        }
        while self.imm_reserve.len() < IMM_RESERVE && !self.short_of_memory() {
            match self.take_tile() {
                Some((tile, _)) => self.imm_reserve.push(tile),
                None => self.no_memory = Some(std::time::Instant::now()),
            }
        }
    }
}

/// `list` names a tile, for a test that only looks at when that is forgotten.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn name_for_test(list: usize) {
    TILES.note(list, TILE);
}

/// What is known of the GPU's writes into the page view tile `w` shows now: noted for the tile,
/// marked at its entry, and pinned as this one.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn marks(w: usize) -> [bool; 3] {
    let g = lock_state_in(&STATE, &FORGOTTEN);
    let s = g.as_ref().expect("the windows' state");
    let (e, of) = (s.mapped.get(&w), &s.free.mirror_gpu_writes);
    [of.seen_gpu_written.contains(&w), e.is_some_and(|e| e.gpu_written), e.is_some_and(|e| of.pinned_committed.get(&w) == Some(&e.gen))]
}

/// Where the CPU has what view tile `w` shows.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn shown_from(w: usize) -> Option<usize> {
    if let Under::Cpu(c) = tile_shows(w) { Some(c) } else { None }
}

/// Every view tile no submit used lately is to give its memory back. Whether `w` did.
#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn evict_cold(w: usize) -> bool {
    let mut g = lock_state_in(&STATE, &FORGOTTEN);
    let s = g.as_mut().expect("the windows' state");
    s.wait_for(s.value);
    s.diag.submits += 4;
    let cap = std::mem::replace(&mut s.view_mirror_cap, 1);
    let _ = s.evict_cold_mirrors_to_cap(s.value);
    s.view_mirror_cap = cap;
    !s.mapped.contains_key(&w)
}

/// View tile `w` is to be filled again with all the CPU has there, as if none of it had been sent.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn refill(w: usize) {
    let mut g = lock_state_in(&STATE, &FORGOTTEN);
    let s = g.as_mut().expect("the windows' state");
    let e = s.mapped.get_mut(&w).expect("the tile is there");
    e.sent.iter_mut().for_each(|p| *p = None);
    s.fill.push(w);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn names_anything(list: usize) -> bool {
    !USES.of([list]).is_empty() || !TILES.of([list]).is_empty()
}

/// Whether no list names anything that needs memory.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn nothing_named() -> bool {
    USES.none() && TILES.none()
}

/// How long a list waits for memory. Some comes back as the GPU gets on with what it has and the
/// title frees some.
const LONGEST: std::time::Duration = std::time::Duration::from_secs(5);

thread_local! {
    /// The tiles of the submit this thread prepares, and until when they may be waited for.
    static DUE: std::cell::RefCell<Option<(Vec<usize>, std::time::Instant)>> = const { std::cell::RefCell::new(None) };
    /// What shaders were said to write (`submit::shader_will_write`) that a preparation of this
    /// submit took. None: no submit.
    static SHADER_WRITES: std::cell::RefCell<Option<Vec<(usize, usize)>>> = const { std::cell::RefCell::new(None) };
}

/// Held while a submit is prepared: its tiles are looked at again there (`due_tiles`), as the title
/// may have mapped other pages since `wait_for_memory`.
pub(in crate::hle::d3d12x) struct Due(());

impl Due {
    fn begin(tiles: Option<(Vec<usize>, std::time::Instant)>) -> Due {
        DUE.with(|d| d.replace(tiles));
        SHADER_WRITES.with(|w| w.replace(Some(Vec::new())));
        Due(())
    }
}

impl Drop for Due {
    fn drop(&mut self) {
        DUE.with(|d| d.take());
        SHADER_WRITES.with(|w| w.take());
    }
}

/// A preparation of this thread's submit took `asks`, which no other gets: those of shaders are
/// kept until the submit is over. (Not known is whose they are: another list's, or one's that went
/// out already, are marked with them, as the first time.)
pub(super) fn keep_shader_writes(asks: &[submit::WriteAsk]) {
    if asks.iter().any(|a| a.2) {
        SHADER_WRITES.with(|w| {
            if let Some(w) = w.borrow_mut().as_mut() {
                w.extend(asks.iter().filter(|a| a.2).map(|a| (a.0, a.1)));
            }
        });
    }
}

pub(super) fn shader_writes_asked() -> Vec<(usize, usize)> {
    SHADER_WRITES.with(|w| w.borrow().clone().unwrap_or_default())
}

pub(super) fn has_shader_writes_asked() -> bool {
    SHADER_WRITES.with(|w| w.borrow().as_ref().is_some_and(|v| !v.is_empty()))
}

pub(super) fn due_tiles() -> Vec<usize> {
    DUE.with(|d| d.borrow().as_ref().map_or_else(Vec::new, |d| d.0.clone()))
}

/// Of the submit this thread prepares, the lists `done` ran: a tile only they write into needs no
/// memory any more, and the title may have taken it back. The time to wait stays as it began.
pub(in crate::hle::d3d12x) fn only_due_for(done: &[*mut std::ffi::c_void], left: &[*mut std::ffi::c_void]) {
    DUE.with(|d| {
        if let Some((tiles, _)) = d.borrow_mut().as_mut() {
            let of = |lists: &[*mut std::ffi::c_void]| TILES.of(lists.iter().map(|&l| l as usize));
            let (ran, needed) = (of(done), of(left));
            tiles.retain(|w| ran.binary_search(w).is_err() || needed.binary_search(w).is_ok());
        }
    })
}

/// The submit this thread prepares found a tile without memory after all (`NoMemory`): wait for
/// it, within the time `wait_for_memory` began. To be called with no lock held. False: it is over.
pub(in crate::hle::d3d12x) fn wait_for_due() -> bool {
    let Some((tiles, until)) = DUE.with(|d| d.borrow().clone()) else { return false };
    std::thread::sleep(std::time::Duration::from_millis(5));
    std::time::Instant::now() < until && wait_in(|| tiles_lack(&tiles), until, || ())
}

/// The look at the tiles inside a submit's preparation finds one without memory until then, and how
/// often it did.
#[cfg(test)]
static REFUSED: Mutex<(Option<std::time::Instant>, usize)> = Mutex::new((None, 0));

#[cfg(test)]
pub(in crate::hle::d3d12x) fn refuse_recheck_until(t: std::time::Instant) {
    *REFUSED.lock().unwrap() = (Some(t), 0);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn rechecks_refused() -> usize {
    REFUSED.lock().unwrap().1
}

#[cfg(test)]
pub(super) fn recheck_refused() -> bool {
    if std::env::var_os("UCL_DIAG").is_some() { std::thread::sleep(std::time::Duration::from_millis(20)); }
    let mut g = REFUSED.lock().unwrap();
    let no = g.0.is_some_and(|t| std::time::Instant::now() < t);
    g.1 += no as usize;
    no
}

/// More changed pages than a submit takes wait before the next.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn remap_backlog() {
    REMAPS.lock().unwrap().extend((1..=MIRROR_ASKS_MAX).map(|k| k * TILE));
    REMAPPING.store(true, Ordering::Release);
}

/// Wait until everything `lists` name has its memory. To be called before anything of the submit
/// is prepared, with no lock held. None: it did not come, and the lists must not run.
pub(in crate::hle::d3d12x) fn wait_for_memory(lists: impl IntoIterator<Item = usize>) -> Option<Due> {
    if USES.none() && TILES.none() {
        return Some(Due::begin(None));
    }
    let lists: Vec<usize> = lists.into_iter().collect();
    let (used, tiles) = (USES.of(lists.iter().copied()), TILES.of(lists.iter().copied()));
    let since = std::time::Instant::now();
    let until = since + LONGEST;
    let got = (used.is_empty() || wait_in(|| buffers_lack(&OWED_BUFFERS, &used), until, || drop(retry_owed_buffers(false))))
        && (tiles.is_empty() || wait_in(|| tiles_lack(&tiles), until, || ()));
    static HELD: AtomicU64 = AtomicU64::new(0);
    let ms = since.elapsed().as_millis();
    if ms >= 5 && (HELD.fetch_add(1, Ordering::Relaxed) + 1).is_power_of_two() {
        crate::xlog_warn!("sparse: a submit waited {ms} ms for the memory of {} buffers and {} tiles it names", used.len(), tiles.len());
    }
    got.then(|| Due::begin((!tiles.is_empty()).then_some((tiles, until))))
}

pub(super) fn buffers_lack(owed: &Mutex<FxHashMap<usize, OwedBuffer>>, used: &[usize]) -> bool {
    let g = owed.lock().unwrap();
    used.iter().any(|res| g.contains_key(res))
}

fn tiles_lack(tiles: &[usize]) -> bool {
    let (lacks, prio) = {
        let mut g = lock_state_in(&STATE, &FORGOTTEN);
        let _held = holding(Holder::Buffers);
        let Some(s) = g.as_mut() else { return false };
        (unsafe { !s.give_imm_tiles(tiles) }, s.take_pending_priority_heaps())
    };
    unsafe { apply_pending_priorities(prio) };
    lacks
}

/// Until nothing `lacks` memory, with a `retry` in between; false when it is `until`.
pub(super) fn wait_in(lacks: impl Fn() -> bool, until: std::time::Instant, mut retry: impl FnMut()) -> bool {
    while lacks() {
        retry();
        if !lacks() {
            break;
        }
        if std::time::Instant::now() >= until {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    true
}

#[cfg(all(test, feature = "t-d3d12x-sparse"))]
mod tests {
    use super::*;

    /// After a wait inside a submit, what only the lists that ran wrote into is not waited for; a
    /// tile no list is known for still is. The time stays as it began.
    #[test]
    fn the_rest_of_a_submit_waits_for_its_own_tiles_only() {
        let (ran, left) = (0x5043_0010usize, 0x5043_0020usize);
        let tiles = |of: &[usize]| of.iter().map(|k| k * TILE).collect::<Vec<_>>();
        for (list, of) in [(ran, [1, 2]), (left, [2, 3])] {
            tiles(&of).into_iter().for_each(|w| TILES.note(list, w));
        }
        let until = std::time::Instant::now() + LONGEST;
        let due = Due::begin(Some((tiles(&[1, 2, 3, 4]), until)));
        only_due_for(&[], &[ran as _, left as _]);
        assert_eq!(due_tiles(), tiles(&[1, 2, 3, 4]));
        only_due_for(&[ran as _], &[left as _]);
        assert_eq!(due_tiles(), tiles(&[2, 3, 4]));
        assert_eq!(DUE.with(|d| d.borrow().as_ref().map(|d| d.1)), Some(until));
        keep_shader_writes(&[(TILE, 4, true), (2 * TILE, 8, false)]);
        assert_eq!(shader_writes_asked(), [(TILE, 4)], "a list's own writes are known without");
        drop(due);
        keep_shader_writes(&[(TILE, 4, true)]);
        assert!(shader_writes_asked().is_empty() && due_tiles().is_empty(), "for one submit only");
        TILES.forget(ran);
        TILES.forget(left);
    }
}

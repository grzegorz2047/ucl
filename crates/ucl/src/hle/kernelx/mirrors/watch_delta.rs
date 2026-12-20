//! Optional incremental mirror coverage. The owning Pages lock covers both the
//! mapping tree and the journal. Nothing stores dirty bits or replaces a write watch.
use super::{BTreeMap, Mutex, Shown, PAGE, WATCH_BLOCK, WATCH_BLOCK_SHIFT};
use std::sync::OnceLock;

const MAX_EDGES: usize = 2048;
const MAX_BLOCKS: usize = 4096;
const MAX_BUCKETS: usize = 4096;
const CHUNK: usize = 64 * PAGE;

type Span = (usize, usize);
type Tree = BTreeMap<usize, Shown>;

pub(super) fn report(checked: bool, mismatch: bool) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static TOTAL: AtomicU64 = AtomicU64::new(0);
    static CHECKED: AtomicU64 = AtomicU64::new(0);
    static BAD: AtomicU64 = AtomicU64::new(0);
    let calls = TOTAL.fetch_add(1, Relaxed) + 1;
    let hits = CHECKED.fetch_add(u64::from(checked), Relaxed) + u64::from(checked);
    let bad = BAD.fetch_add(u64::from(mismatch), Relaxed) + u64::from(mismatch);
    if mismatch || calls.is_power_of_two() || calls % 256 == 0 {
        crate::xlog_info!(
            "mirror delta verification: calls={calls} compared={hits} mismatches={bad}"
        );
    }
}

pub(super) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("UCL_WATCH_MIRROR_DELTA").as_deref() {
            Ok("1") => 1,
            Ok("verify") => 2,
            _ => 0,
        },
    )
}

#[derive(Default)]
pub(super) struct Tracker(OnceLock<Mutex<State>>);

#[derive(Default)]
struct State {
    plan: Option<Plan>,
    edges: Vec<(usize, usize, bool)>,
    displaced: Vec<usize>,
    overflow: bool,
    disabled: bool,
}

impl Tracker {
    // Writers already hold Pages exclusively. No mutex, allocation, or global
    // policy lookup on this path. Include every alias, even within a GPU block.
    #[inline]
    pub(super) fn note(&mut self, g: usize, at: usize, add: bool) {
        let Some(cell) = self.0.get_mut() else { return };
        let Ok(s) = cell.get_mut() else { return };
        if s.plan.is_none() || s.overflow || s.disabled {
            return;
        }
        if s.edges.len() == MAX_EDGES {
            s.overflow = true;
        } else {
            s.edges.push((g >> WATCH_BLOCK_SHIFT, at, add));
        }
    }

    // Only entered under a Pages read lock. A busy/poisoned tracker always
    // falls through to the authoritative fresh lookup, never waits for a reader.
    pub(super) fn update(&self, shown: &Tree, blocks: &[usize]) -> Option<Vec<Span>> {
        if blocks.is_empty()
            || blocks.len() > MAX_BLOCKS
            || *blocks.last()? > ((usize::MAX - WATCH_BLOCK) >> WATCH_BLOCK_SHIFT)
            || blocks.windows(2).any(|p| p[0] >= p[1])
        {
            return None;
        }
        let mut s = self.0.get_or_init(Default::default).try_lock().ok()?;
        if s.disabled {
            return None;
        }
        // Avoid dismantling a useful index for a transient, very different
        // selection. Keep the edges until that plan is next consumed. If the
        // new selection persists, rebuild directly instead of editing both sets.
        if s.plan
            .as_ref()
            .is_some_and(|p| Plan::large_change(&p.selected, blocks))
        {
            if s.displaced.is_empty() || Plan::large_change(&s.displaced, blocks) {
                s.displaced.clear();
                s.displaced.extend_from_slice(blocks);
                return None;
            }
            s.plan = None;
            s.edges.clear();
            s.overflow = false;
        }
        s.displaced.clear();
        let mut plan = s.plan.take().unwrap_or_default();
        let overflow = std::mem::take(&mut s.overflow);
        if s.edges.capacity() < MAX_EDGES {
            let needed = MAX_EDGES - s.edges.len();
            s.edges.try_reserve_exact(needed).ok()?;
        }
        let outcome = if overflow {
            None
        } else {
            plan.apply(shown, blocks, &s.edges)
        };
        s.edges.clear();
        // An incomplete plan is discarded. The next update starts from the tree.
        outcome?;
        let ranges = plan.ranges();
        s.plan = Some(plan);
        Some(ranges)
    }

    pub(super) fn disable(&self) {
        // Only reached on a shadow mismatch. Serialize before permanently
        // switching this tracker off. No other path waits for the tracker.
        if let Some(cell) = self.0.get() {
            if let Ok(mut s) = cell.lock() {
                s.disabled = true;
                s.plan = None;
                s.edges.clear();
            }
        }
    }
}

struct Bucket {
    refs: [u32; 64],
    mask: u64,
}

#[derive(Default)]
struct Plan {
    selected: Vec<usize>,
    buckets: BTreeMap<usize, Bucket>,
}

impl Plan {
    fn large_change(previous: &[usize], next: &[usize]) -> bool {
        const LIMIT: usize = 96;
        if previous.len().abs_diff(next.len()) > LIMIT {
            return true;
        }
        if previous == next {
            return false;
        }
        let (mut i, mut j, mut changes) = (0, 0, 0);
        while i < previous.len() && j < next.len() {
            let (old, new) = (previous[i], next[j]);
            changes += usize::from(old != new);
            if changes > LIMIT {
                return true;
            }
            i += usize::from(old <= new);
            j += usize::from(new <= old);
        }
        changes + (previous.len() - i) + (next.len() - j) > LIMIT
    }

    fn adjust(&mut self, at: usize, add: bool) -> Option<()> {
        if at & (PAGE - 1) != 0 || at > usize::MAX - PAGE {
            return None;
        }
        let base = at & !(CHUNK - 1);
        let bit = (at - base) / PAGE;
        if add {
            let entry = self.buckets.entry(base).or_insert_with(|| Bucket {
                refs: [0; 64],
                mask: 0,
            });
            entry.refs[bit] = entry.refs[bit].checked_add(1)?;
            entry.mask |= 1u64 << bit;
            if self.buckets.len() > MAX_BUCKETS {
                return None;
            }
        } else {
            let entry = self.buckets.get_mut(&base)?;
            entry.refs[bit] = entry.refs[bit].checked_sub(1)?;
            if entry.refs[bit] == 0 {
                entry.mask &= !(1u64 << bit);
                if entry.mask == 0 {
                    self.buckets.remove(&base);
                }
            }
        }
        Some(())
    }

    fn block(&mut self, shown: &Tree, id: usize, add: bool) -> Option<()> {
        let start = id << WATCH_BLOCK_SHIFT;
        for (_, page) in shown.range(start..start + WATCH_BLOCK) {
            if page.at != 0 {
                self.adjust(page.at, add)?;
            }
        }
        Some(())
    }

    fn apply(
        &mut self,
        shown: &Tree,
        next: &[usize],
        edges: &[(usize, usize, bool)],
    ) -> Option<()> {
        // First bring the old selection to the current snapshot. Only then can
        // we subtract removed blocks and add new ones using the current tree.
        for &(id, at, add) in edges {
            if self.selected.binary_search(&id).is_ok() {
                self.adjust(at, add)?;
            }
        }
        if self.selected == next {
            return Some(());
        }
        let (mut i, mut j) = (0, 0);
        while i < self.selected.len() || j < next.len() {
            let old = self.selected.get(i).copied().unwrap_or(usize::MAX);
            let new = next.get(j).copied().unwrap_or(usize::MAX);
            if old < new {
                self.block(shown, old, false)?;
            }
            if new < old {
                self.block(shown, new, true)?;
            }
            i += usize::from(old <= new);
            j += usize::from(new <= old);
        }
        self.selected.clear();
        self.selected.extend_from_slice(next);
        Some(())
    }

    fn ranges(&self) -> Vec<Span> {
        let mut out: Vec<Span> = Vec::new();
        for (&base, b) in &self.buckets {
            let mut word = b.mask;
            while word != 0 {
                let lo = word.trailing_zeros() as usize;
                let hi = lo + (word >> lo).trailing_ones() as usize;
                let a = base + lo * PAGE;
                let z = base + hi * PAGE;
                match out.last_mut() {
                    Some(last) if last.1 == a => last.1 = z,
                    _ => out.push((a, z)),
                }
                word = if hi == 64 { 0 } else { word & (u64::MAX << hi) };
            }
        }
        out
    }
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests {
    use super::super::watch_runs;
    use super::*;

    // The real Pages mutators also publish process-wide MAPPED and CHANGE_SEQ.
    // Local fixtures model the link/unlink contract without touching those globals.
    #[derive(Default)]
    struct Fixture {
        shown: Tree,
        watch_delta: Tracker,
    }

    impl Fixture {
        fn set(&mut self, g: usize, page: usize, at: usize, tile: bool, call: u64) {
            if self
                .shown
                .get(&g)
                .is_some_and(|e| e.page == page && e.at == at)
            {
                return;
            }
            self.unset(g);
            self.shown.insert(
                g,
                Shown {
                    page,
                    at,
                    tile,
                    call,
                    seq: 1,
                },
            );
            if at != 0 {
                self.watch_delta.note(g, at, true);
            }
        }

        fn unset(&mut self, g: usize) {
            if let Some(old) = self.shown.remove(&g) {
                if old.at != 0 {
                    self.watch_delta.note(g, old.at, false);
                }
            }
        }

        fn place(&mut self, g: usize, at: usize, tile: bool, changed: Option<u64>) {
            if let Some(old) = self.shown.get(&g).copied() {
                self.set(g, old.page, at, tile, changed.unwrap_or(old.call));
            }
        }
    }

    fn compare(p: &Fixture, blocks: &[usize]) {
        let expected = watch_runs::build(&p.shown, blocks, 0).0;
        assert_eq!(p.watch_delta.update(&p.shown, blocks), Some(expected));
    }

    #[test]
    fn exact_aliases_across_blocks_and_bucket_boundaries() {
        let mut p = Fixture::default();
        let a = WATCH_BLOCK;
        let b = 2 * a;
        let addr = CHUNK - PAGE;
        p.set(a, 1, addr, false, 1);
        p.set(a + PAGE, 1, addr, false, 1);
        p.set(b, 1, addr, true, 1);
        p.set(b + PAGE, 2, CHUNK, true, 1);
        compare(&p, &[1, 2]);
        p.unset(a);
        p.unset(a + PAGE);
        compare(&p, &[1, 2]);
        p.place(b, 0, true, None);
        compare(&p, &[1, 2]);
        p.place(b, addr, false, Some(99));
        compare(&p, &[1]);
        compare(&p, &[2]);
        p.place(b, CHUNK, false, None);
        p.unset(b + PAGE);
        compare(&p, &[1, 2]);
        p.unset(b);
        compare(&p, &[2]);
    }

    #[test]
    fn randomized_remaps_matches_full_scan_after_every_batch() {
        let mut p = Fixture::default();
        let mut seed = 0x879a_ab68_f23c_4512u64;
        let mut rand = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        let mut selection = vec![1, 3, 5, 7];
        for i in 0..4000u64 {
            for _ in 0..1 + rand() % 10 {
                let g = (32 + rand() % 384) * PAGE;
                let at = (rand() % 193) * PAGE;
                match rand() % 6 {
                    0 => p.unset(g),
                    1 => p.place(g, at, false, None),
                    2 => p.place(g, at, true, Some(i)),
                    3 => {
                        p.set(g, 0, 0, false, i);
                    }
                    _ => {
                        p.set(g, at + PAGE, at, true, i);
                    }
                }
            }
            if i % 7 == 0 {
                selection = (1usize..13).filter(|_| rand() % 3 != 0).collect();
                if selection.is_empty() {
                    selection.push(1);
                }
            }
            compare(&p, &selection);
        }
    }

    #[test]
    fn overflow_and_unsupported_addresses_force_fresh() {
        let mut p = Fixture::default();
        p.set(PAGE, 1, PAGE, false, 1);
        compare(&p, &[0]);
        for i in 0..MAX_EDGES + 1 {
            p.place(PAGE, (i % 2 + 1) * PAGE, false, None);
        }
        assert!(p.watch_delta.update(&p.shown, &[0]).is_none());
        compare(&p, &[0]);
        for bad in [PAGE + 1, usize::MAX, usize::MAX - (PAGE - 1)] {
            p.place(PAGE, bad, false, None);
            assert!(p.watch_delta.update(&p.shown, &[0]).is_none());
            p.place(PAGE, PAGE, false, None);
            compare(&p, &[0]);
        }
        for blocks in [
            &[1, 0][..],
            &[0, 0],
            &[usize::MAX],
            &[],
            &vec![0; MAX_BLOCKS + 1],
        ] {
            assert!(p.watch_delta.update(&p.shown, blocks).is_none());
        }
    }

    #[test]
    fn readers_never_wait_on_a_busy_tracker() {
        let mut p = Fixture::default();
        p.set(PAGE, 1, PAGE, false, 1);
        compare(&p, &[0]);
        let guard = p.watch_delta.0.get().unwrap().lock().unwrap();
        assert!(p.watch_delta.update(&p.shown, &[0]).is_none());
        drop(guard);
        compare(&p, &[0]);
        p.watch_delta.disable();
        p.unset(PAGE);
        assert!(p.watch_delta.update(&p.shown, &[0]).is_none());
    }

    #[test]
    fn displaced_selection_keeps_changes_until_return_or_rebuild() {
        let mut p = Fixture::default();
        let a: Vec<_> = (1..=144).collect();
        let b: Vec<_> = (201..=344).collect();
        for &id in a.iter().chain(&b) {
            p.set(id * WATCH_BLOCK, id, id * PAGE, false, 1);
        }
        compare(&p, &a);
        p.unset(17 * WATCH_BLOCK);
        assert!(p.watch_delta.update(&p.shown, &b).is_none());
        p.place(10 * WATCH_BLOCK, 255 * PAGE, true, None);
        compare(&p, &a);
        assert!(p.watch_delta.update(&p.shown, &b).is_none());
        p.unset(330 * WATCH_BLOCK);
        compare(&p, &b);
        assert!(p.watch_delta.update(&p.shown, &a).is_none());
        compare(&p, &a);
    }

    #[test]
    fn rolling_window_after_a_large_move_rebuilds_on_second_lookup() {
        let mut p = Fixture::default();
        let select = |offset| (offset..offset + 256).collect::<Vec<usize>>();
        for id in 1..900 {
            p.set(id * WATCH_BLOCK, id, id * PAGE, true, 1);
        }
        compare(&p, &select(1));
        assert!(p.watch_delta.update(&p.shown, &select(540)).is_none());
        p.place(549 * WATCH_BLOCK, 800 * PAGE, false, None);
        compare(&p, &select(541));
        compare(&p, &select(542));
        assert!(p.watch_delta.update(&p.shown, &select(100)).is_none());
        assert!(p.watch_delta.update(&p.shown, &select(300)).is_none());
        compare(&p, &select(301));
    }

    #[test]
    fn fragmented_span_limit_drops_partial_results() {
        let mut p = Fixture::default();
        let selected: Vec<_> = (0..=MAX_BUCKETS / 32).collect();
        for i in 0..=MAX_BUCKETS {
            p.set(i * PAGE, i + 1, (i + 1) * CHUNK, false, 1);
        }
        assert!(p.watch_delta.update(&p.shown, &selected).is_none());
        p.unset(MAX_BUCKETS * PAGE);
        compare(&p, &selected);
    }

    #[test]
    fn readers_race_with_place_set_and_unset() {
        let shared = std::sync::RwLock::new(Fixture::default());
        let readers = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for n in 0..3 {
                let lock = &shared;
                let hits = &readers;
                scope.spawn(move || {
                    for i in 0..1500 {
                        let p = lock.read().unwrap();
                        let selected = [0, 1, 2 + (i + n) % 8];
                        if let Some(got) = p.watch_delta.update(&p.shown, &selected) {
                            assert_eq!(got, watch_runs::build(&p.shown, &selected, 0).0);
                            hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                });
            }
            for i in 0..1500 {
                let mut p = shared.write().unwrap();
                p.set((i % 320) * PAGE, i + 1, (1 + i % 137) * PAGE, true, 1);
                p.place(((i + 19) % 320) * PAGE, (1 + i % 87) * PAGE, false, None);
                p.unset(((i + 72) % 320) * PAGE);
            }
        });
        assert!(readers.load(std::sync::atomic::Ordering::Relaxed) > 0);
        let p = shared.read().unwrap();
        // All readers may finish before the writer's last burst. In this case
        // require the documented full-read fallback once, then a fresh plan.
        let overflow = p.watch_delta.0.get().unwrap().lock().unwrap().overflow;
        if overflow {
            assert!(p.watch_delta.update(&p.shown, &[0, 1, 2, 3]).is_none());
        }
        compare(&p, &[0, 1, 2, 3]);
    }
}

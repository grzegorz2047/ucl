//! Periodic (10 s) dead-memory breakdown per committed and `small_tex` class (`#4153` A1).
//!
//! All locks are acquired strictly one at a time (never nested):
//! `small_tex::POOL` -> `real::COMMITTED_DEFAULT` -> `vram::DEFERRED` -> `NOT_KEPT_IN_STEP` ->
//! `TEXTURES` -> `OTHER_DEAD_SINCE`.

use super::*;
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

const DEAD_CLASS_AGE: Duration = Duration::from_secs(20);

/// Leaf lock tracking continuous overlap duration for `CommittedOwner::Other` entries that live in
/// `NOT_KEPT_IN_STEP` rather than `Table::shadowed`.
static OTHER_DEAD_SINCE: std::sync::LazyLock<Mutex<HashMap<usize, Instant>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DeadMemoryClasses {
    small_count: usize,
    small_heap_bytes: u64,
    small_used_bytes: u64,
    small_dead_bytes: u64,
    small_all_dead_heaps: usize,
    small_total_heaps: usize,
    small_older_same_count: usize,
    small_older_same_bytes: u64,
    small_older_diff_count: usize,
    small_older_diff_bytes: u64,

    tracked_count: usize,
    tracked_bytes: u64,
    tracked_dead_bytes: u64,
    small_def_count: usize,
    small_def_bytes: u64,
    small_def_dead_bytes: u64,
    tracked_older_same_count: usize,
    tracked_older_same_bytes: u64,
    tracked_older_diff_count: usize,
    tracked_older_diff_bytes: u64,

    other_count: usize,
    other_bytes: u64,
    other_dead_bytes: u64,
    other_non_placed_bytes: u64,
    other_older_same_count: usize,
    other_older_same_bytes: u64,
    other_older_diff_count: usize,
    other_older_diff_bytes: u64,
    other_older_nk_count: usize,
    other_older_nk_bytes: u64,

    small_rel_ended: u64,
    small_rel_bytes: u64,
    small_rel_back: u64,
}

impl DeadMemoryClasses {
    fn is_empty(&self) -> bool {
        self.small_count == 0
            && self.small_heap_bytes == 0
            && self.tracked_count == 0
            && self.tracked_bytes == 0
            && self.other_count == 0
            && self.other_bytes == 0
            && self.small_rel_ended == 0
    }

    fn format_line(&self) -> String {
        let mb = |b: u64| b >> 20;
        format!(
            "dead memory (>20s, 10 s): small-tex-heaps {} ({} MB heaps, {} MB used, {} MB dead [{}/{} heaps all-dead], older-exact same {}/{}MB diff {}/{}MB); tracked-committed-sampled {} ({} MB [small-def {} {} MB], {} MB dead [small-def {} MB], older-exact same {}/{}MB diff {}/{}MB); other-committed-default {} ({} MB, {} MB dead, {} MB non-placed, older-exact same {}/{}MB diff {}/{}MB nk {}/{}MB); small-released {} ({} MB), {} came back",
            self.small_count,
            mb(self.small_heap_bytes),
            mb(self.small_used_bytes),
            mb(self.small_dead_bytes),
            self.small_all_dead_heaps,
            self.small_total_heaps,
            self.small_older_same_count,
            mb(self.small_older_same_bytes),
            self.small_older_diff_count,
            mb(self.small_older_diff_bytes),
            self.tracked_count,
            mb(self.tracked_bytes),
            self.small_def_count,
            mb(self.small_def_bytes),
            mb(self.tracked_dead_bytes),
            mb(self.small_def_dead_bytes),
            self.tracked_older_same_count,
            mb(self.tracked_older_same_bytes),
            self.tracked_older_diff_count,
            mb(self.tracked_older_diff_bytes),
            self.other_count,
            mb(self.other_bytes),
            mb(self.other_dead_bytes),
            mb(self.other_non_placed_bytes),
            self.other_older_same_count,
            mb(self.other_older_same_bytes),
            self.other_older_diff_count,
            mb(self.other_older_diff_bytes),
            self.other_older_nk_count,
            mb(self.other_older_nk_bytes),
            self.small_rel_ended,
            mb(self.small_rel_bytes),
            self.small_rel_back,
        )
    }
}

fn dxgi_format_family(fmt: u32) -> u32 {
    match fmt {
        1..=4 => 1,
        5..=8 => 5,
        9..=14 => 9,
        15..=18 => 15,
        19..=22 => 19,
        23..=25 | 116 | 117 => 23,
        27..=32 => 27,
        33..=38 => 33,
        39..=43 => 39,
        44..=47 => 44,
        48..=52 => 48,
        53..=59 => 53,
        60..=64 => 60,
        70..=72 => 70,
        73..=75 => 73,
        76..=78 => 76,
        79..=81 => 79,
        82..=84 => 82,
        87 | 90 | 91 => 90,
        88 | 92 | 93 => 92,
        94..=96 => 94,
        97..=99 => 97,
        _ => fmt,
    }
}

fn exact_shape(tex: &xg::Texture) -> (u32, u32, u32, u32, u32, u32, u32) {
    let (w, h, array, depth) = tex.texels().map_or((0, 0, 0, 0), |s| (s.width, s.height, s.array, s.depth));
    (tex.dimension(), w, h, array, depth, tex.mips, dxgi_format_family(tex.format))
}

/// Map every non-newest active `by_res` entry sharing an exact `(va, end)` range to whether its
/// `(dimension, w, h, array, depth, mips, format_family)` matches the newest entry's (`active_seq`).
fn older_exact_by_res(table: &Table) -> HashMap<usize, bool> {
    let mut groups: HashMap<(usize, usize), Vec<(u64, usize, (u32, u32, u32, u32, u32, u32, u32))>> =
        HashMap::new();
    for (&res, e) in &table.by_res {
        let key = (e.va, e.va.saturating_add(e.tex.size() as usize));
        let seq = table.active_seq.get(&res).copied().unwrap_or(0);
        groups.entry(key).or_default().push((seq, res, exact_shape(&e.tex)));
    }
    let mut out = HashMap::new();
    for v in groups.into_values() {
        if v.len() <= 1 {
            continue;
        }
        let newest = v.iter().max_by_key(|&&(seq, res, _)| (seq, res)).unwrap();
        let newest_shape = newest.2;
        for &(_, res, shape) in &v {
            if res != newest.1 {
                out.insert(res, shape == newest_shape);
            }
        }
    }
    out
}

#[inline]
fn ranges_overlap(a0: usize, a1: usize, b0: usize, b1: usize) -> bool {
    a0 < b1 && b0 < a1
}

/// Evaluate which `other_entries` are currently overlapped by a newer different-range placement
/// (either in `table` or in `not_kept`), plus compute the `small_tex` and `tracked` class totals.
/// Caller holds only `TEXTURES` (`table`); `OTHER_DEAD_SINCE` is updated strictly afterwards.
#[allow(clippy::too_many_arguments)]
fn classify_under_table(
    now: Instant,
    dead_for: Duration,
    small_heap_bytes: u64,
    small_total_heaps: usize,
    small_entries: &[(usize, u64, usize)],
    tracked_committed: &[(usize, u64)],
    deferred_small: &[(usize, u64)],
    other_entries: &[(usize, u64)],
    not_kept: &HashMap<usize, (usize, usize, u64)>,
    table: &Table,
) -> (DeadMemoryClasses, Vec<(usize, u64, bool)>) {
    let mut out = DeadMemoryClasses {
        small_count: small_entries.len(),
        small_heap_bytes,
        small_total_heaps,
        ..Default::default()
    };

    let older_exact = older_exact_by_res(table);

    let mut occupied_heaps: HashSet<usize> = HashSet::new();
    let mut live_heaps: HashSet<usize> = HashSet::new();
    for &(res, bytes, heap_idx) in small_entries {
        occupied_heaps.insert(heap_idx);
        out.small_used_bytes = out.small_used_bytes.saturating_add(bytes);
        if table.dead_since(res).is_some_and(|s| now.saturating_duration_since(s) >= dead_for) {
            out.small_dead_bytes = out.small_dead_bytes.saturating_add(bytes);
        } else {
            live_heaps.insert(heap_idx);
        }
        match older_exact.get(&res).copied() {
            Some(true) => {
                out.small_older_same_count += 1;
                out.small_older_same_bytes = out.small_older_same_bytes.saturating_add(bytes);
            }
            Some(false) => {
                out.small_older_diff_count += 1;
                out.small_older_diff_bytes = out.small_older_diff_bytes.saturating_add(bytes);
            }
            None => {}
        }
    }
    out.small_all_dead_heaps = occupied_heaps.difference(&live_heaps).count();

    for &(res, bytes) in tracked_committed {
        out.tracked_count += 1;
        out.tracked_bytes = out.tracked_bytes.saturating_add(bytes);
        if table.dead_since(res).is_some_and(|s| now.saturating_duration_since(s) >= dead_for) {
            out.tracked_dead_bytes = out.tracked_dead_bytes.saturating_add(bytes);
        }
        match older_exact.get(&res).copied() {
            Some(true) => {
                out.tracked_older_same_count += 1;
                out.tracked_older_same_bytes = out.tracked_older_same_bytes.saturating_add(bytes);
            }
            Some(false) => {
                out.tracked_older_diff_count += 1;
                out.tracked_older_diff_bytes = out.tracked_older_diff_bytes.saturating_add(bytes);
            }
            None => {}
        }
    }
    for &(placeholder, bytes) in deferred_small {
        out.tracked_count += 1;
        out.tracked_bytes = out.tracked_bytes.saturating_add(bytes);
        out.small_def_count += 1;
        out.small_def_bytes = out.small_def_bytes.saturating_add(bytes);
        if table.dead_since(placeholder).is_some_and(|s| now.saturating_duration_since(s) >= dead_for) {
            out.tracked_dead_bytes = out.tracked_dead_bytes.saturating_add(bytes);
            out.small_def_dead_bytes = out.small_def_dead_bytes.saturating_add(bytes);
        }
        match older_exact.get(&placeholder).copied() {
            Some(true) => {
                out.tracked_older_same_count += 1;
                out.tracked_older_same_bytes = out.tracked_older_same_bytes.saturating_add(bytes);
            }
            Some(false) => {
                out.tracked_older_diff_count += 1;
                out.tracked_older_diff_bytes = out.tracked_older_diff_bytes.saturating_add(bytes);
            }
            None => {}
        }
    }

    let mut other_overlaps = Vec::new();
    for &(res, bytes) in other_entries {
        out.other_count += 1;
        out.other_bytes = out.other_bytes.saturating_add(bytes);
        if table.shadowed.contains_key(&res) {
            if table.dead_since(res).is_some_and(|s| now.saturating_duration_since(s) >= dead_for) {
                out.other_dead_bytes = out.other_dead_bytes.saturating_add(bytes);
            }
        } else if let Some(&(va, size, my_seq)) = not_kept.get(&res) {
            let end = va.saturating_add(size);
            let covered_by_table = table.has_newer_different_overlap(res, va, end, my_seq);
            let covered_by_not_kept = !covered_by_table
                && not_kept.iter().any(|(&ores, &(ova, osize, oseq))| {
                    ores != res
                        && oseq > my_seq
                        && (ova != va || osize != size)
                        && ranges_overlap(va, end, ova, ova.saturating_add(osize))
                });
            let exact_older_nk = table.active_overlaps(va, end).into_iter().any(|(ova, ores, oend)| {
                ores != res
                    && ova == va
                    && oend == end
                    && table.active_seq.get(&ores).copied().unwrap_or(0) > my_seq
            }) || not_kept.iter().any(|(&ores, &(ova, osize, oseq))| {
                ores != res && oseq > my_seq && ova == va && osize == size
            });
            if exact_older_nk {
                out.other_older_nk_count += 1;
                out.other_older_nk_bytes = out.other_older_nk_bytes.saturating_add(bytes);
            }
            other_overlaps.push((res, bytes, covered_by_table || covered_by_not_kept));
        } else {
            out.other_non_placed_bytes = out.other_non_placed_bytes.saturating_add(bytes);
            match older_exact.get(&res).copied() {
                Some(true) => {
                    out.other_older_same_count += 1;
                    out.other_older_same_bytes = out.other_older_same_bytes.saturating_add(bytes);
                }
                Some(false) => {
                    out.other_older_diff_count += 1;
                    out.other_older_diff_bytes = out.other_older_diff_bytes.saturating_add(bytes);
                }
                None => {}
            }
        }
    }

    (out, other_overlaps)
}

fn update_other_dead_since(
    now: Instant,
    dead_for: Duration,
    other_since: &mut HashMap<usize, Instant>,
    overlaps: &[(usize, u64, bool)],
) -> u64 {
    let mut next = HashMap::new();
    let mut dead_bytes = 0u64;
    for &(res, bytes, covered) in overlaps {
        if covered {
            let from = other_since.get(&res).copied().unwrap_or(now);
            next.insert(res, from);
            if now.saturating_duration_since(from) >= dead_for {
                dead_bytes = dead_bytes.saturating_add(bytes);
            }
        }
    }
    *other_since = next;
    dead_bytes
}

#[allow(clippy::too_many_arguments)]
fn compute_dead_memory_classes(
    now: Instant,
    dead_for: Duration,
    small_heap_bytes: u64,
    small_total_heaps: usize,
    small_entries: &[(usize, u64, usize)],
    tracked_committed: &[(usize, u64)],
    deferred_small: &[(usize, u64)],
    other_entries: &[(usize, u64)],
    not_kept: &HashMap<usize, (usize, usize, u64)>,
    table: &Table,
    other_since: &mut HashMap<usize, Instant>,
) -> DeadMemoryClasses {
    let (mut out, overlaps) = classify_under_table(
        now,
        dead_for,
        small_heap_bytes,
        small_total_heaps,
        small_entries,
        tracked_committed,
        deferred_small,
        other_entries,
        not_kept,
        table,
    );
    let extra_dead = update_other_dead_since(now, dead_for, other_since, &overlaps);
    out.other_dead_bytes = out.other_dead_bytes.saturating_add(extra_dead);
    out
}

/// Periodic `UCL_ACTIVITY=1` (10 s) dead-memory line per committed and `small_tex` class.
pub fn dead_memory_classes_line() -> Option<String> {
    if !super::super::memory_report::enabled() {
        return None;
    }
    let device = super::super::real::device_raw() as usize;
    if device == 0 {
        return None;
    }
    let now = Instant::now();
    let (small_heap_bytes, small_total_heaps, small_entries) =
        super::super::small_tex::live_l1_snapshot(device);
    let (tracked_committed, other_entries) =
        super::super::real::committed_default_entries_pair(device);
    let deferred_small = super::super::vram::deferred_small_committed_entries_for(device);
    let not_kept: HashMap<usize, (usize, usize, u64)> = NOT_KEPT_IN_STEP
        .lock()
        .unwrap()
        .iter()
        .map(|(&k, &v)| (k, v))
        .collect();
    let (mut classes, overlaps) = {
        let t = TEXTURES.lock().unwrap();
        classify_under_table(
            now,
            DEAD_CLASS_AGE,
            small_heap_bytes,
            small_total_heaps,
            &small_entries,
            &tracked_committed,
            &deferred_small,
            &other_entries,
            &not_kept,
            &t,
        )
    };
    let extra_dead = {
        let mut since = OTHER_DEAD_SINCE.lock().unwrap();
        update_other_dead_since(now, DEAD_CLASS_AGE, &mut since, &overlaps)
    };
    classes.other_dead_bytes = classes.other_dead_bytes.saturating_add(extra_dead);
    let (sm_end, sm_bytes, sm_back) = super::super::vram::dead_textures::small_stats();
    classes.small_rel_ended = sm_end;
    classes.small_rel_bytes = sm_bytes;
    classes.small_rel_back = sm_back;
    (!classes.is_empty()).then(|| classes.format_line())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_desc(w: u64, h: u32) -> [u8; 0x38] {
        let mut d = [0u8; 0x38];
        d[0..4].copy_from_slice(&3u32.to_le_bytes()); // TEXTURE2D
        d[0x10..0x18].copy_from_slice(&w.to_le_bytes());
        d[0x18..0x1c].copy_from_slice(&h.to_le_bytes());
        d[0x1c..0x1e].copy_from_slice(&1u16.to_le_bytes());
        d[0x1e..0x20].copy_from_slice(&1u16.to_le_bytes());
        d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
        d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        d[0x2c..0x30].copy_from_slice(&0x105u32.to_le_bytes());
        d
    }

    fn mk_entry(va: usize, tex: &Arc<xg::Texture>, placed: bool) -> Entry {
        Entry {
            device: 1,
            committed_bytes: 0,
            committed_reason: CommittedReason::None,
            va,
            src: va,
            in_gpu_view: false,
            in_view: false,
            paged: false,
            tex: Arc::clone(tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written: false,
            written_call: 0,
            gpu_writers: Vec::new(),
            cpu_backed: true,
            placed,
            unmapped: false,
            generation: 0,
            known: Default::default(),
            target: false,
            dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
        }
    }

    #[test]
    fn dead_memory_classes_respects_20s_age_exact_alias_uncover_heaps_and_other_seq() {
        let t0 = Instant::now();
        let dead_for = Duration::from_secs(20);
        let tex_16k = Arc::new(xg::Texture::new(&mk_desc(64, 64)).unwrap());
        let tex_64k = Arc::new(xg::Texture::new(&mk_desc(128, 128)).unwrap());
        assert_eq!((tex_16k.size(), tex_64k.size()), (0x4000, 0x1_0000));

        let mut tbl = Table::new();
        let mut other_since = HashMap::new();

        // small_tex resources: 1 & 2 on heap 0 (both will die), 3 on heap 1 (dies), 4 on heap 1 (lives).
        tbl.insert_at(1, mk_entry(0x10_0000, &tex_16k, false), t0);
        tbl.insert_at(2, mk_entry(0x10_4000, &tex_16k, false), t0);
        tbl.insert_at(3, mk_entry(0x10_8000, &tex_16k, false), t0);
        tbl.insert_at(4, mk_entry(0x20_0000, &tex_16k, false), t0);

        // tracked committed (10) and exact same-range format alias (11), plus prefer_committed (20).
        tbl.insert_at(10, mk_entry(0x30_0000, &tex_16k, false), t0);
        tbl.insert_at(11, mk_entry(0x30_0000, &tex_16k, false), t0);
        tbl.insert_at(20, mk_entry(0x40_0000, &tex_16k, false), t0);

        // Exact same-range alias does NOT set dead_since on 10 or 11.
        assert!(tbl.dead_since(10).is_none());
        assert!(tbl.dead_since(11).is_none());

        // `not_kept` entries for `other committed DEFAULT`:
        // 30 placed BEFORE newer cover 90 (will die); 31 placed AFTER older cover 1 (stays alive); 32 non-placed.
        let mut not_kept = HashMap::new();
        let seq_30 = PLACEMENT_SEQ.fetch_add(1, Ordering::Relaxed);
        not_kept.insert(30, (0x50_0000, 0x4000, seq_30));

        // Newer different-range placements at t0 cover 1, 2, 3, 20, and 30.
        tbl.insert_at(90, mk_entry(0x10_0000, &tex_64k, false), t0);
        tbl.insert_at(91, mk_entry(0x40_0000, &tex_64k, false), t0);
        tbl.insert_at(92, mk_entry(0x50_0000, &tex_64k, false), t0);
        let seq_31 = PLACEMENT_SEQ.fetch_add(1, Ordering::Relaxed);
        not_kept.insert(31, (0x20_0000, 0x4000, seq_31));

        let small_entries = vec![(1, 0x4000, 0), (2, 0x4000, 0), (3, 0x4000, 1), (4, 0x4000, 1)];
        let tracked = vec![(10, 0x10000), (11, 0x10000)];
        let small_def = vec![(20, 0x20000)];
        let other = vec![(30, 0x10000), (31, 0x10000), (32, 0x8000)];

        // At t0 + 19s: nothing is dead yet.
        let s19 = compute_dead_memory_classes(
            t0 + Duration::from_secs(19),
            dead_for,
            4 << 20,
            2,
            &small_entries,
            &tracked,
            &small_def,
            &other,
            &not_kept,
            &tbl,
            &mut other_since,
        );
        assert_eq!(s19.small_dead_bytes, 0);
        assert_eq!(s19.small_all_dead_heaps, 0);
        assert_eq!(s19.tracked_dead_bytes, 0);
        assert_eq!(s19.small_def_dead_bytes, 0);
        assert_eq!(s19.other_dead_bytes, 0);
        assert_eq!(s19.other_non_placed_bytes, 0x8000);

        // At t0 + 39s (20s past t0+19s when `other_since` first observed 30):
        // - 1, 2, 3 dead; heap 0 is all-dead (1/2), heap 1 still has live 4.
        // - 10 & 11 still alive (same-range alias); 20 dead.
        // - 30 dead (covered by newer 92); 31 alive (only older overlap 4).
        let s39 = compute_dead_memory_classes(
            t0 + Duration::from_secs(39),
            dead_for,
            4 << 20,
            2,
            &small_entries,
            &tracked,
            &small_def,
            &other,
            &not_kept,
            &tbl,
            &mut other_since,
        );
        assert_eq!(s39.small_dead_bytes, 3 * 0x4000);
        assert_eq!(s39.small_all_dead_heaps, 1);
        assert_eq!(s39.tracked_dead_bytes, 0x20000);
        assert_eq!(s39.small_def_dead_bytes, 0x20000);
        assert_eq!(s39.other_dead_bytes, 0x10000);
        assert_eq!(s39.other_non_placed_bytes, 0x8000);

        // Covering exact-range pair 10 & 11 with a different-range texture starts their dead clock.
        tbl.insert_at(93, mk_entry(0x30_0000, &tex_64k, false), t0 + Duration::from_secs(40));
        assert!(tbl.dead_since(10).is_some());
        assert!(tbl.dead_since(11).is_some());
        let s59 = compute_dead_memory_classes(
            t0 + Duration::from_secs(59),
            dead_for,
            4 << 20,
            2,
            &small_entries,
            &tracked,
            &small_def,
            &other,
            &not_kept,
            &tbl,
            &mut other_since,
        );
        assert_eq!(s59.tracked_dead_bytes, 0x20000, "10 & 11 only dead 19s");
        let s60 = compute_dead_memory_classes(
            t0 + Duration::from_secs(60),
            dead_for,
            4 << 20,
            2,
            &small_entries,
            &tracked,
            &small_def,
            &other,
            &not_kept,
            &tbl,
            &mut other_since,
        );
        assert_eq!(s60.tracked_dead_bytes, 0x40000, "10, 11, and 20 all dead >= 20s");

        // Uncovering 20 via remove(91) resets its dead_since and dead bytes immediately.
        tbl.remove_with_pending(91);
        assert!(tbl.dead_since(20).is_none());
        let s_uncovered = compute_dead_memory_classes(
            t0 + Duration::from_secs(61),
            dead_for,
            4 << 20,
            2,
            &small_entries,
            &tracked,
            &small_def,
            &other,
            &not_kept,
            &tbl,
            &mut other_since,
        );
        assert_eq!(s_uncovered.small_def_dead_bytes, 0);
        assert_eq!(s_uncovered.tracked_dead_bytes, 0x20000);
    }

    #[test]
    fn exact_range_older_entries_split_same_shape_vs_diff_shape() {
        let mk_fmt_desc = |w: u64, h: u32, fmt: u32| {
            let mut d = mk_desc(w, h);
            d[0x20..0x24].copy_from_slice(&fmt.to_le_bytes());
            d
        };
        let t0 = Instant::now();
        let rgba_unorm = Arc::new(xg::Texture::new(&mk_fmt_desc(64, 64, 28)).unwrap());
        let rgba_srgb = Arc::new(xg::Texture::new(&mk_fmt_desc(64, 64, 29)).unwrap());
        let r32_uint = Arc::new(xg::Texture::new(&mk_fmt_desc(64, 64, 42)).unwrap());
        let rect_diff = Arc::new(xg::Texture::new(&mk_fmt_desc(128, 32, 28)).unwrap());
        assert_eq!(rgba_unorm.size(), rgba_srgb.size());
        assert_eq!(rgba_unorm.size(), r32_uint.size());
        assert_eq!(rgba_unorm.size(), rect_diff.size());

        let mut tbl = Table::new();
        let mut other_since = HashMap::new();
        // Exact range A: RGBA8_UNORM (older) + RGBA8_UNORM_SRGB (newer) -> same shape/family.
        tbl.insert_at(100, mk_entry(0x60_0000, &rgba_unorm, false), t0);
        tbl.insert_at(101, mk_entry(0x60_0000, &rgba_srgb, false), t0);
        // Exact range B: RGBA8_UNORM (older) + R32_UINT (newer) -> different format family.
        tbl.insert_at(200, mk_entry(0x70_0000, &rgba_unorm, false), t0);
        tbl.insert_at(201, mk_entry(0x70_0000, &r32_uint, false), t0);
        // Exact range C: 64x64 (older) + 128x32 (newer) -> different dimensions.
        tbl.insert_at(300, mk_entry(0x80_0000, &rgba_unorm, false), t0);
        tbl.insert_at(301, mk_entry(0x80_0000, &rect_diff, false), t0);

        let tracked = vec![
            (100, 0x10000),
            (101, 0x10000),
            (200, 0x20000),
            (201, 0x20000),
            (300, 0x40000),
            (301, 0x40000),
        ];
        let s = compute_dead_memory_classes(
            t0,
            Duration::from_secs(20),
            0,
            0,
            &[],
            &tracked,
            &[],
            &[],
            &HashMap::new(),
            &tbl,
            &mut other_since,
        );
        assert_eq!(s.tracked_older_same_count, 1);
        assert_eq!(s.tracked_older_same_bytes, 0x10000);
        assert_eq!(s.tracked_older_diff_count, 2);
        assert_eq!(s.tracked_older_diff_bytes, 0x60000);
    }
}

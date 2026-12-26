#![cfg(feature = "t-d3d12x-vram")]
use super::*;

const K64: usize = 0x1_0000;
const MIB: usize = 1 << 20;

#[test]
fn note_use_epoch_survives_pending_to_superseded_without_a_gap() {
    let mut r = Registry::default();
    let now = Instant::now();
    let args = Backing::Pages(3);
    r.place(1, K64, (K64, 3 * K64), args, Kind::Target, Desc::default(), now, false, true);
    assert!(r.mark_remap_pending(1, 7));
    let old_count = r.superseded_count;
    let before = first_note_use_epoch(old_count, r.min_pending_epoch());
    assert_eq!(before, 8);
    r.place(2, 2 * K64, (2 * K64, 4 * K64), args, Kind::Target, Desc::default(), now, false, true);
    // The old two-load gate could read old_count then the new pending count.
    assert_eq!((old_count, r.pending_by_epoch.len()), (0, 0));
    let after = first_note_use_epoch(r.superseded_count, r.min_pending_epoch());
    assert_eq!(after, 0);
    assert!(r.unmapped_keys.contains(&1));
    assert!(r.use_again_checked(1, 8).is_some());
    assert_eq!(first_note_use_epoch(0, u64::MAX), u64::MAX);
}

#[test]
fn overflow_filter_coverage_publication_and_bounds() {
    let f = UnmappedFilter::new();
    let seq = AtomicU64::new(2);
    let len = AtomicUsize::new(0);
    for n in [UNMAPPED_SNAP_CAP + 1, 512, 2048, FILTER_LIMIT] {
        let mut keys: HashSet<_> = (0..n).map(|k| k * K64).collect();
        keys.insert(usize::MAX);
        keys.remove(&0);
        len.store(n, Ordering::Relaxed);
        f.publish(&keys);
        let absent = |key, start| f.absent(key, start, &seq, &len);
        for &key in &keys {
            assert!(!absent(key, 2));
        }
        let miss = (1..K64).find(|&k| absent(k, 2)).unwrap();
        assert!(!absent(miss, 1));
        assert!(!absent(miss, 0));
        seq.store(3, Ordering::Release);
        assert!(!absent(miss, 2));
        keys.remove(&usize::MAX);
        keys.insert(miss);
        f.publish(&keys);
        seq.store(4, Ordering::Release);
        for &key in &keys {
            assert!(!absent(key, 4));
        }
        let other = (1..K64).find(|&k| absent(k, 4)).unwrap();
        for unsupported in [0, UNMAPPED_SNAP_CAP, FILTER_LIMIT + 1] {
            len.store(unsupported, Ordering::Relaxed);
            assert!(!absent(other, 4));
        }
        seq.store(2, Ordering::Release);
    }
}

/// A placement looked at, not retiring: (its sequence number, its cases).
fn place(r: &mut Registry, res: usize, va: usize, pages: (usize, usize), kind: Kind) -> (u64, Vec<Case>) {
    on(r, res, va, pages, Backing::Pages(1), kind)
}

fn on(r: &mut Registry, res: usize, va: usize, pages: (usize, usize), backing: Backing, kind: Kind) -> (u64, Vec<Case>) {
    let p = r.place(res, va, pages, backing, kind, Desc::default(), Instant::now(), true, false);
    (p.seq, p.cases)
}

/// A placement retiring, not looked at: (the ones it supersedes, the ones to map again).
fn retiring(r: &mut Registry, res: usize, at: usize, len: usize, kind: Kind) -> (Vec<usize>, Vec<usize>) {
    let p = r.place(res, at, (at, at + len), Backing::Pages(1), kind, Desc::default(), Instant::now(), false, true);
    assert!(p.cases.is_empty(), "not looked at");
    (p.victims, p.remap)
}

/// The superseded ones the title holds, as the registry counts them and as they are.
fn superseded(r: &Registry) -> Vec<usize> {
    let mut v: Vec<usize> = r.live.keys().copied().filter(|&k| r.superseded(k)).collect();
    v.sort_unstable();
    assert_eq!(v.len(), r.unmapped);
    v
}

fn overlaps(cases: &[Case]) -> Vec<(usize, Overlap)> {
    cases.iter().map(|c| (c.old, c.overlap)).collect()
}

/// Placements are classified by how their pages lie to the live ones'.
#[test]
fn a_placement_is_classified_by_its_pages() {
    let mut r = Registry::default();
    let x = 0x40_0000_0000usize;
    // a 14.4 MiB target, then: the same pages, an R8 target inside it, one partly over its end,
    // one around all of it, one past it
    assert!(place(&mut r, 1, x, (x, x + 0xe7_0000), Kind::Target).1.is_empty());
    assert_eq!(overlaps(&place(&mut r, 2, x, (x, x + 0xe7_0000), Kind::Target).1), [(1, Overlap::Same)]);
    let (_, c) = place(&mut r, 3, x + 0xba_0000, (x + 0xba_0000, x + 0xe4_0000), Kind::Target);
    assert_eq!(overlaps(&c), [(1, Overlap::Inside), (2, Overlap::Inside)]);
    let (_, c) = place(&mut r, 4, x + 0xe0_0000, (x + 0xe0_0000, x + 0x120_0000), Kind::Sampled);
    assert_eq!(overlaps(&c), [(1, Overlap::Partial), (2, Overlap::Partial), (3, Overlap::Partial)]);
    assert_eq!(c[0].kinds, (Kind::Sampled, Kind::Target));
    let (_, c) = place(&mut r, 5, x - K64, (x - K64, x + 0x200_0000), Kind::Sampled);
    assert_eq!(overlaps(&c), [(1, Overlap::Around), (2, Overlap::Around), (3, Overlap::Around), (4, Overlap::Around)]);
    assert!(place(&mut r, 6, x + 0x200_0000, (x + 0x200_0000, x + 0x210_0000), Kind::Sampled).1.is_empty());
}

/// Ranges that only touch share nothing; nor do placements on other video memory.
#[test]
fn neighbours_and_other_memory_share_nothing() {
    let mut r = Registry::default();
    let x = 0x10_0000_0000usize;
    place(&mut r, 1, x, (x, x + 4 * MIB), Kind::Target);
    assert!(place(&mut r, 2, x + 4 * MIB, (x + 4 * MIB, x + 8 * MIB), Kind::Target).1.is_empty());
    assert!(place(&mut r, 3, x - MIB, (x - MIB, x), Kind::Sampled).1.is_empty());
    // (another device's pages, an arena)
    assert!(on(&mut r, 4, x, (x, x + 4 * MIB), Backing::Pages(2), Kind::Target).1.is_empty());
    assert!(on(&mut r, 5, x, (x, x + 4 * MIB), Backing::Arena(7), Kind::Target).1.is_empty());
    let (_, c) = on(&mut r, 6, x + MIB, (x + MIB, x + 2 * MIB), Backing::Arena(7), Kind::Target);
    assert_eq!(overlaps(&c), [(5, Overlap::Inside)]);
}

/// A texture at a 4 KiB-aligned address with no page of its own (`vram::owned_pages`) shares
/// tiles only with one at the same address.
#[test]
fn textures_without_pages_of_their_own_share_by_address() {
    let mut r = Registry::default();
    let x = 0x20_0000_0000usize + 0x1000;
    let first = x.next_multiple_of(K64);
    place(&mut r, 1, x, (first, first), Kind::Sampled);
    assert!(place(&mut r, 2, x + 0x2000, (first, first), Kind::Sampled).1.is_empty(), "another address: other tiles");
    assert_eq!(overlaps(&place(&mut r, 3, x, (first, first), Kind::Sampled).1), [(1, Overlap::Same)]);
    // (one with pages from the next 64 KiB on)
    assert_eq!(overlaps(&place(&mut r, 4, x, (first, first + K64), Kind::Target).1), [(1, Overlap::Around), (3, Overlap::Around)]);
}

/// A placement over 2 MiB blocks is found from each of them, and once.
#[test]
fn a_large_placement_is_found_once_from_every_block() {
    let mut r = Registry::default();
    let x = 0x30_0000_0000usize;
    place(&mut r, 1, x, (x, x + 64 * MIB), Kind::Target);
    for at in [x, x + 31 * MIB, x + 64 * MIB - K64] {
        let (_, c) = place(&mut r, 100 + at, at, (at, at + K64), Kind::Sampled);
        assert_eq!(overlaps(&c), [(1, Overlap::Inside)], "at {at:#x}");
        r.remove(100 + at);
    }
}

/// Sequence numbers and ages count placements; a released one is found until it is gone, and
/// an object's address placed again is a new placement.
#[test]
fn released_ones_stay_until_gone_and_sequence_numbers_count_placements() {
    let mut r = Registry::default();
    let x = 0x50_0000_0000usize;
    let (s1, _) = place(&mut r, 1, x, (x, x + 2 * MIB), Kind::Target);
    place(&mut r, 2, x + 8 * MIB, (x + 8 * MIB, x + 9 * MIB), Kind::Target);
    assert!(r.release(1).is_empty());
    let (s3, c) = place(&mut r, 3, x + MIB, (x + MIB, x + 3 * MIB), Kind::Sampled);
    assert_eq!((s3 - s1, c.len(), c[0].ago, c[0].old_seq, c[0].released), (2, 1, 2, s1, true));
    assert!(r.remove(1).is_some() && r.remove(1).is_none());
    assert!(place(&mut r, 4, x, (x, x + MIB), Kind::Target).1.is_empty(), "1 is gone, 3 starts where 4 ends");
    // (the address of object 4 again, elsewhere: the old placement is not found)
    let (_, c) = place(&mut r, 4, x + 8 * MIB, (x + 8 * MIB, x + 9 * MIB), Kind::Target);
    assert_eq!(overlaps(&c), [(2, Overlap::Same)]);
    assert!(place(&mut r, 5, x, (x, x + K64), Kind::Target).1.is_empty(), "object 4 was moved, object 3 starts past it");
    assert!(r.blocks.values().flatten().all(|res| r.live.contains_key(res)));
}

/// The 2 s line's counts by kind: the newer one's first.
#[test]
fn the_counts_line_names_the_kinds_newer_first() {
    assert_eq!(kinds_index((Kind::Target, Kind::Target)), 0);
    assert_eq!(kinds_index((Kind::Sampled, Kind::Target)), 1);
    assert_eq!(kinds_index((Kind::Target, Kind::Sampled)), 2);
    assert_eq!(kinds_index((Kind::Sampled, Kind::Sampled)), 3);
    let line = counts_line(&[9, 2, 1, 1, 2, 0, 0, 0, 0, 3, 0, 1, 4, 3, 1]);
    assert!(line.starts_with("D3D12.X: placements (2 s): 9 made, 2 aliases at the same range (1 sampled over a target), 3 partial overlaps (tt/st/ts/ss 1/2/0/0), 3 one inside the other (tt/st/ts/ss 0/0/3/0)"), "{line}");
    assert!(line.ends_with("; 4 older ones superseded, 3 retired (off the shared pages), 1 used again"), "{line}");
}

/// Only a target the title holds, still mapped, on the title's pages, and on other pages than
/// the newer one is superseded.
#[test]
fn only_a_held_mapped_target_on_other_pages_is_superseded() {
    let pages = Backing::Pages(1);
    for o in [Overlap::Inside, Overlap::Around, Overlap::Partial] {
        assert!(supersedes(o, Kind::Target, pages, false, true), "{o:?}");
    }
    assert!(!supersedes(Overlap::Same, Kind::Target, pages, false, true), "an alias stays shared");
    assert!(!supersedes(Overlap::Partial, Kind::Sampled, pages, false, true), "title_textures retires sampled ones");
    assert!(!supersedes(Overlap::Partial, Kind::Target, Backing::Arena(3), false, true), "no tiles in an arena");
    assert!(!supersedes(Overlap::Partial, Kind::Target, pages, true, true), "released");
    assert!(!supersedes(Overlap::Partial, Kind::Target, pages, false, false), "superseded already");
}

/// A sampled texture over part of a target supersedes it; the target is mapped again when the
/// newer one is released while the title holds it. An alias and an older sampled one are not.
#[test]
fn a_placement_over_other_pages_of_a_target_supersedes_it_until_released() {
    let mut r = Registry::default();
    let x = 0x60_0000_0000usize;
    assert_eq!(retiring(&mut r, 1, x, 0xe7_0000, Kind::Target), (vec![], vec![]));
    assert_eq!(retiring(&mut r, 2, x, 0xe7_0000, Kind::Target), (vec![], vec![]), "the same pages: an alias");
    assert_eq!(retiring(&mut r, 3, x + 16 * MIB, MIB, Kind::Sampled), (vec![], vec![]));
    assert_eq!(retiring(&mut r, 4, x + 0xe0_0000, 2 * MIB, Kind::Sampled), (vec![1, 2], vec![]), "over both aliases' ends");
    assert_eq!(superseded(&r), [1, 2]);
    assert!(r.use_again(3).is_empty(), "never superseded");
    assert_eq!(retiring(&mut r, 5, x + 16 * MIB + K64, K64, Kind::Target), (vec![], vec![]), "over a sampled one: title_textures");
    let mut back = r.release(4);
    back.sort_unstable();
    assert_eq!(back, [1, 2]);
    assert!(superseded(&r).is_empty());
    assert!(r.release(4).is_empty(), "once");
}

/// A placement over several targets supersedes each; with one of them released by the title
/// first, only the others are mapped again.
#[test]
fn a_placement_over_several_targets_supersedes_each() {
    let mut r = Registry::default();
    let x = 0x70_0000_0000usize;
    for k in 0..3 {
        retiring(&mut r, 1 + k, x + k * 4 * MIB, 4 * MIB, Kind::Target);
    }
    assert_eq!(retiring(&mut r, 9, x + MIB, 10 * MIB, Kind::Target).0, [1, 2, 3], "partly, around, partly");
    assert!(r.release(2).is_empty(), "the older one released: nothing to map again");
    assert_eq!(superseded(&r), [1, 3]);
    assert_eq!(r.remove(9), Some(vec![1, 3]));
    assert!(superseded(&r).is_empty());
    assert!(r.live[&1].over.is_empty() && r.live[&1].under.is_empty());
}

/// When the newer one goes while a still newer one the title holds lies over other pages of
/// the old one, that one supersedes it from then on.
#[test]
fn the_next_newer_one_keeps_a_target_superseded() {
    let mut r = Registry::default();
    let x = 0x80_0000_0000usize;
    retiring(&mut r, 1, x, 8 * MIB, Kind::Target);
    assert_eq!(retiring(&mut r, 2, x, 2 * MIB, Kind::Sampled).0, [1]);
    assert_eq!(retiring(&mut r, 3, x + 6 * MIB, 4 * MIB, Kind::Sampled).0, Vec::<usize>::new(), "superseded already");
    assert!(r.release(2).is_empty(), "3 still lies over it");
    assert_eq!(superseded(&r), [1]);
    assert_eq!(r.live[&1].under, [3]);
    assert_eq!(r.release(3), [1]);
    assert!(superseded(&r).is_empty());
}

/// A superseded target the title uses again goes back on the shared pages, and the newer
/// one's release then has nothing to map again.
#[test]
fn a_superseded_target_used_again_is_mapped_again() {
    let mut r = Registry::default();
    let x = 0x90_0000_0000usize;
    retiring(&mut r, 1, x, 4 * MIB, Kind::Target);
    assert_eq!(retiring(&mut r, 2, x + 3 * MIB, 4 * MIB, Kind::Target).0, [1]);
    assert_eq!(r.use_again(1), [2]);
    assert!(superseded(&r).is_empty());
    assert!(r.use_again(1).is_empty(), "once");
    assert!(r.release(2).is_empty());
    // (superseded again by a later placement; then the title releases the old one)
    assert_eq!(retiring(&mut r, 3, x + MIB, MIB, Kind::Sampled).0, [1]);
    assert!(r.release(1).is_empty() && superseded(&r).is_empty());
    assert!(r.use_again(1).is_empty(), "released");
    assert!(r.remove(3).unwrap().is_empty());
}

/// A sampled alias at the same address with the same texels (e.g. R9G9B9E5 over an R32_UINT
/// UAV target) must not supersede the target even when their owned page ranges differ by a
/// trailing page.
#[test]
fn same_address_same_texels_alias_pair_does_not_supersede() {
    let mut r = Registry::default();
    let at = 0x10_7720_7400usize;
    let p0 = at.next_multiple_of(K64);
    let d = |format: i32, flags: i32| Desc { width: 640, height: 360, depth: 1, mips: 1, format, flags };
    let out_uav = r.place(1, at, (p0, p0 + 14 * K64), Backing::Pages(1), Kind::Target, d(42, 4), Instant::now(), false, true);
    assert!(out_uav.victims.is_empty());
    let out_srv = r.place(2, at, (p0, p0 + 15 * K64), Backing::Pages(1), Kind::Sampled, d(67, 0), Instant::now(), false, true);
    assert!(out_srv.victims.is_empty(), "same-VA same-texels alias must not supersede its UAV target");
    assert!(!r.superseded(1));
    assert_eq!(r.unmapped, 0);
}

/// A target superseded by a newer overlapping placement at another address is remapped when
/// used again (e.g. via descriptor-table binding).
#[test]
fn superseded_target_remaps_on_use_again() {
    let mut r = Registry::default();
    let at = 0x10_b69b_c200usize;
    let p0 = at.next_multiple_of(K64);
    let d = |format: i32| Desc { width: 480, height: 272, depth: 1, mips: 1, format, flags: 4 };
    r.place(10, at, (p0, p0 + 7 * K64), Backing::Pages(1), Kind::Target, d(24), Instant::now(), false, true);
    let out = r.place(11, at - 0x7_f800, (p0 - 7 * K64, p0 + K64), Backing::Pages(1), Kind::Target, d(42), Instant::now(), false, true);
    assert_eq!(out.victims, vec![10]);
    assert!(r.superseded(10));
    assert_eq!(r.unmapped, 1);
    assert_eq!(r.use_again(10), vec![11]);
    assert!(!r.superseded(10));
    assert_eq!(r.unmapped, 0);
}

/// When `vram::remap_if_unmapped` is refused by `UCL_LOCAL_BUDGET`, `mark_remap_pending` restores
/// the placement to unmapped (`pending_remaps` incremented, `superseded_count` stays 0 so
/// `any_superseded()` / per-draw table scan switches off), gates `note_use` retries on
/// `RECLAIM_OPEN_EPOCH` moving past the refusal epoch, and counts distinct refused targets once.
#[test]
fn refused_remap_stays_pending_until_retried_or_released() {
    let mut r = Registry::default();
    let x = 0xa0_0000_0000usize;
    retiring(&mut r, 1, x, 4 * MIB, Kind::Target);
    assert_eq!(retiring(&mut r, 2, x + 3 * MIB, 4 * MIB, Kind::Target).0, [1]);
    assert!(r.superseded(1));
    assert!(!r.remap_pending(1));
    assert_eq!((r.unmapped, r.superseded_count, r.pending_by_epoch.len()), (1, 1, 0));

    // Path 1: `use_again_checked` refused at epoch 5 -> stays pending, `superseded_count == 0`,
    // same-epoch `use_again_checked` returns None (no retry storm), next epoch retries.
    assert_eq!(r.use_again_checked(1, 5), Some(vec![2]));
    assert!(r.mark_remap_pending(1, 5), "first refusal for target 1 must count as distinct target");
    assert!(r.remap_pending(1));
    assert!(!r.superseded(1), "pending remap must not be treated as superseded by unmap_if_superseded");
    assert_eq!((r.unmapped, r.superseded_count, r.pending_by_epoch.len()), (1, 0, 1));
    assert_eq!(r.min_pending_epoch(), 5);
    assert_eq!(r.use_again_checked(1, 5), None, "same epoch must not trigger a retry storm");
    assert_eq!(r.use_again_checked(1, 6), Some(vec![]), "moved epoch must retry via note_use");
    assert_eq!((r.unmapped, r.superseded_count, r.pending_by_epoch.len()), (0, 0, 0));
    assert_eq!(r.min_pending_epoch(), u64::MAX);

    // Path 2: refused again at epoch 6 -> second refusal on same target is NOT a new distinct target;
    // incremental `pending_by_epoch` tracks minimum across multiple targets (epochs 6 and 9) in O(1).
    assert!(!r.mark_remap_pending(1, 6), "second refusal for same target must not double-count targets");
    retiring(&mut r, 3, x + 20 * MIB, 4 * MIB, Kind::Target);
    assert!(r.mark_remap_pending(3, 9));
    assert_eq!((r.unmapped, r.superseded_count, r.pending_by_epoch.len()), (2, 0, 2));
    assert_eq!(r.min_pending_epoch(), 6);
    assert_eq!(r.use_again_checked(1, 7), Some(vec![]));
    assert_eq!(r.min_pending_epoch(), 9, "min_pending_epoch must advance incrementally to remaining epoch");
    assert_eq!(r.release(2), Vec::<usize>::new());
    assert_eq!(r.take_pending_remaps(), vec![3]);
    assert_eq!((r.unmapped, r.superseded_count, r.pending_by_epoch.len()), (0, 0, 0));
    assert_eq!(r.min_pending_epoch(), u64::MAX);

    // Path 3: released while pending -> balances both `unmapped` and `pending_by_epoch`.
    assert!(!r.mark_remap_pending(1, 7));
    assert_eq!((r.unmapped, r.superseded_count, r.pending_by_epoch.len()), (1, 0, 1));
    assert_eq!(r.min_pending_epoch(), 7);
    assert!(r.release(1).is_empty());
    assert_eq!((r.unmapped, r.superseded_count, r.pending_by_epoch.len()), (0, 0, 0));
    assert_eq!(r.min_pending_epoch(), u64::MAX);
    assert!(!r.remap_pending(1));
}

/// Review finding #1: a pending-remap target A must NOT be remapped back under a newer live
/// overlapping placement C on the reclaim edge.
/// - `place(C)` with `retire=true` immediately converts pending A -> superseded under C (without
///   emitting a redundant unmap victim since A is already unmapped).
/// - `take_pending_remaps()` also runs `release()`'s newer-live-overlap filter as defense in depth
///   (e.g. if C was placed with `retire=false`), converting A -> superseded under C instead of
///   remapping it.
#[test]
fn pending_target_is_superseded_by_newer_placement_and_filtered_by_take_pending() {
    let x = 0xb0_0000_0000usize;

    // Case A: A superseded by B -> B released -> A pending -> C placed with retire=true.
    let mut r = Registry::default();
    retiring(&mut r, 1, x, 4 * MIB, Kind::Target);
    assert_eq!(retiring(&mut r, 2, x + 3 * MIB, 4 * MIB, Kind::Target).0, [1]);
    assert_eq!(r.release(2), vec![1]);
    assert!(r.mark_remap_pending(1, 10));
    assert!(r.remap_pending(1));
    assert_eq!((r.unmapped, r.superseded_count, r.pending_by_epoch.len()), (1, 0, 1));

    let (victims, remap) = retiring(&mut r, 3, x + 2 * MIB, 4 * MIB, Kind::Target);
    assert!(victims.is_empty(), "already-unmapped pending target needs no unmap victim");
    assert!(remap.is_empty());
    assert!(!r.remap_pending(1), "newer overlapping C must clear pending state on A");
    assert!(r.superseded(1), "newer overlapping C must immediately supersede pending A");
    assert_eq!((r.unmapped, r.superseded_count, r.pending_by_epoch.len()), (1, 1, 0));
    assert_eq!(r.min_pending_epoch(), u64::MAX);
    assert!(r.take_pending_remaps().is_empty(), "reclaim edge must not remap A under live C");
    assert_eq!(r.release(3), vec![1], "releasing C must uncover and remap A");
    assert_eq!((r.unmapped, r.superseded_count, r.pending_by_epoch.len()), (0, 0, 0));

    // Case B: take_pending_remaps overlap filter converts pending A -> superseded under newer C
    // even when C did not retire A at place() time (e.g. retire=false).
    let mut r2 = Registry::default();
    retiring(&mut r2, 10, x, 4 * MIB, Kind::Target);
    assert_eq!(retiring(&mut r2, 11, x + 3 * MIB, 4 * MIB, Kind::Target).0, [10]);
    assert_eq!(r2.release(11), vec![10]);
    assert!(r2.mark_remap_pending(10, 20));
    let _ = r2.place(12, x + 2 * MIB, (x + 2 * MIB, x + 6 * MIB), Backing::Pages(1), Kind::Target, Desc::default(), Instant::now(), false, false);
    assert!(r2.remap_pending(10));
    assert!(
        r2.take_pending_remaps().is_empty(),
        "take_pending_remaps must not remap pending A under newer live placement C"
    );
    assert!(!r2.remap_pending(10));
    assert!(r2.superseded(10), "take_pending_remaps must convert A to superseded under C");
    assert_eq!((r2.unmapped, r2.superseded_count, r2.pending_by_epoch.len()), (1, 1, 0));
    assert_eq!(r2.min_pending_epoch(), u64::MAX);
    assert_eq!(r2.release(12), vec![10], "C.over must track A so releasing C restores A");
}

/// Placements at distinct virtual addresses that alias overlapping physical-page home intervals
/// must detect Inside/Partial/Around/Same overlaps and supersede the older target; updating a
/// placement's physical ranges after remap re-indexes blocks cleanly.
#[test]
fn physical_home_ranges_detect_cross_va_overlap_and_supersede_older_target() {
    let mut r = Registry::default();
    let va1 = 0x10_0000_0000usize;
    let va2 = 0x20_0000_0000usize;
    let va3 = 0x30_0000_0000usize;
    let va4 = 0x40_0000_0000usize;
    let h_a = 0x90_0000_0000usize;
    let h_b = 0x98_0000_0000usize;

    // Target 1 at VA1 covers scattered physical homes [H_A..H_A+2M, H_B..H_B+2M].
    let p1 = r.place_with_ranges(
        1,
        va1,
        (va1, va1 + 4 * MIB),
        vec![(h_a, h_a + 2 * MIB), (h_b, h_b + 2 * MIB)],
        Backing::Pages(1),
        Kind::Target,
        Desc::default(),
        Instant::now(),
        true,
        true,
    );
    assert!(p1.cases.is_empty() && p1.victims.is_empty());

    // Target 2 at distinct VA2 covers the exact same physical homes -> Overlap::Same (shared, not superseded).
    let p2 = r.place_with_ranges(
        2,
        va2,
        (va2, va2 + 4 * MIB),
        vec![(h_a, h_a + 2 * MIB), (h_b, h_b + 2 * MIB)],
        Backing::Pages(1),
        Kind::Target,
        Desc::default(),
        Instant::now(),
        true,
        true,
    );
    assert_eq!(overlaps(&p2.cases), [(1, Overlap::Same)]);
    assert!(p2.victims.is_empty(), "exact physical alias shares tiles without superseding");

    // Target 3 at distinct VA3 covers a subset [H_B..H_B+1M] -> Overlap::Inside -> supersedes 1 and 2!
    let p3 = r.place_with_ranges(
        3,
        va3,
        (va3, va3 + MIB),
        vec![(h_b, h_b + MIB)],
        Backing::Pages(1),
        Kind::Target,
        Desc::default(),
        Instant::now(),
        true,
        true,
    );
    assert_eq!(overlaps(&p3.cases), [(1, Overlap::Inside), (2, Overlap::Inside)]);
    assert_eq!(p3.victims, [1, 2]);
    assert_eq!(superseded(&r), [1, 2]);

    // Removing 3 releases it (restoring 1 and 2) and clears it from `live`; then update_ranges moves 1 onto new physical home H_C (no longer overlapping H_B).
    let mut back = r.remove(3).expect("placement 3 must be live");
    back.sort_unstable();
    assert_eq!(back, [1, 2]);
    let h_c = 0xA0_0000_0000usize;
    r.update_ranges(1, vec![(h_c, h_c + 2 * MIB)]);

    // Target 4 at VA4 over [H_B..H_B+1M] now supersedes ONLY 2 (not remapped 1).
    let p4 = r.place_with_ranges(
        4,
        va4,
        (va4, va4 + MIB),
        vec![(h_b, h_b + MIB)],
        Backing::Pages(1),
        Kind::Sampled,
        Desc::default(),
        Instant::now(),
        true,
        true,
    );
    assert_eq!(overlaps(&p4.cases), [(2, Overlap::Inside)]);
    assert_eq!(p4.victims, [2]);
    assert!(r.blocks.values().flatten().all(|res| r.live.contains_key(res)));
}

#[test]
fn apply_remapped_ranges_refreshes_registry_on_remap_and_detects_new_physical_alias() {
    let mut r = Registry::default();
    let va1 = 0x11_0000_0000usize;
    let va2 = 0x22_0000_0000usize;
    let va3 = 0x33_0000_0000usize;
    let va4 = 0x44_0000_0000usize;
    let h_a = 0x91_0000_0000usize;
    let h_b = 0x99_0000_0000usize;

    // Target 1 at VA1 starts on physical home H_A and is superseded by target 2 over H_A.
    let _ = r.place_with_ranges(
        1,
        va1,
        (va1, va1 + 2 * MIB),
        vec![(h_a, h_a + 2 * MIB)],
        Backing::Pages(1),
        Kind::Target,
        Desc::default(),
        Instant::now(),
        true,
        true,
    );
    let p2 = r.place_with_ranges(
        2,
        va2,
        (va2, va2 + MIB),
        vec![(h_a, h_a + MIB)],
        Backing::Pages(1),
        Kind::Target,
        Desc::default(),
        Instant::now(),
        true,
        true,
    );
    assert_eq!(p2.victims, [1]);
    assert_eq!(superseded(&r), [1]);

    // Removing 2 releases it (scheduling 1 for remap) and clears it from `live`; map_again applies
    // the updated physical home H_B returned by `vram::remap_if_unmapped_with_ranges` while holding `Registry`.
    assert_eq!(r.remove(2), Some(vec![1]));
    apply_remapped_ranges(&mut r, None);
    assert_eq!(r.live.get(&1).unwrap().ranges, vec![(h_a, h_a + 2 * MIB)]);
    apply_remapped_ranges(&mut r, Some((1, vec![(h_b, h_b + 2 * MIB)])));
    assert_eq!(r.live.get(&1).unwrap().ranges, vec![(h_b, h_b + 2 * MIB)]);

    // A new placement on the OLD physical home H_A must NOT falsely supersede 1.
    let p3 = r.place_with_ranges(
        3,
        va3,
        (va3, va3 + MIB),
        vec![(h_a, h_a + MIB)],
        Backing::Pages(1),
        Kind::Sampled,
        Desc::default(),
        Instant::now(),
        true,
        true,
    );
    assert!(p3.cases.is_empty() && p3.victims.is_empty(), "stale physical home must not falsely overlap remapped target");

    // A new placement on the NEW physical home H_B MUST detect aliasing and supersede 1.
    let p4 = r.place_with_ranges(
        4,
        va4,
        (va4, va4 + MIB),
        vec![(h_b, h_b + MIB)],
        Backing::Pages(1),
        Kind::Sampled,
        Desc::default(),
        Instant::now(),
        true,
        true,
    );
    assert_eq!(overlaps(&p4.cases), [(1, Overlap::Inside)]);
    assert_eq!(p4.victims, [1]);
}

/// Drop guard that simulates final `ID3D12Resource::Release` -> `vram::forget` ->
/// `placements::released` / `placements::gone` on the same thread. If dropped while `REGISTRY` is
/// still locked, `released()` immediately self-deadlocks on the non-reentrant `Mutex`.
struct DropReentersRegistry {
    key: usize,
    dropped: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl Drop for DropReentersRegistry {
    fn drop(&mut self) {
        released(self.key);
        gone(self.key);
        self.dropped.store(true, Ordering::SeqCst);
    }
}

/// RAII cleanup removing synthetic keys from global `REGISTRY` in order so each removal has an
/// empty `over` list and never calls `resource()` on synthetic pointers.
struct RegistryCleanup(Vec<usize>);

impl Drop for RegistryCleanup {
    fn drop(&mut self) {
        for &k in &self.0 {
            gone(k);
        }
    }
}

/// `unmap_if_superseded` must unlock `REGISTRY` strictly before dropping resources returned by
/// `vram::unmap_superseded_target` (completed `HeldUnmap` entries and materialized `deferred_real`),
/// otherwise a final `ID3D12Resource::Release` re-entering `placements::released` / `gone`
/// self-deadlocks on `REGISTRY`.
#[test]
fn unmap_if_superseded_drops_returned_resources_after_unlocking_registry() {
    use std::sync::{atomic::AtomicBool, Arc};

    let _vram_guard = crate::hle::d3d12x::vram::VRAM_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let victim = 0x5EED_0001_0001usize;
    let cover = 0x5EED_0001_0003usize;
    let done_res = 0x5EED_0001_0005usize;
    let va = 0x7D_0000_0000usize;
    let backing = Backing::Pages(0x5EED_0001);
    let _cleanup = RegistryCleanup(vec![done_res, victim, cover]);

    {
        let mut g = REGISTRY.lock().unwrap();
        let r = g.get_or_insert_with(Registry::default);
        let now = Instant::now();
        r.place(victim, va, (va, va + 4 * MIB), backing, Kind::Target, Desc::default(), now, false, true);
        let out = r.place(
            cover,
            va + MIB,
            (va + MIB, va + 3 * MIB),
            backing,
            Kind::Target,
            Desc::default(),
            now,
            false,
            true,
        );
        assert_eq!(out.victims, vec![victim]);
        r.place(
            done_res,
            va + 16 * MIB,
            (va + 16 * MIB, va + 18 * MIB),
            backing,
            Kind::Target,
            Desc::default(),
            now,
            false,
            true,
        );
        publish_counts(r, false);
    }

    assert!(is_superseded(victim));
    assert!(is_live(done_res));

    let unmap_ran = Arc::new(AtomicBool::new(false));
    let drop_ran = Arc::new(AtomicBool::new(false));
    unmap_if_superseded_with(victim, || {
        assert!(
            REGISTRY.try_lock().is_err(),
            "REGISTRY must stay locked while unmap_superseded_target executes"
        );
        unmap_ran.store(true, Ordering::SeqCst);
        vec![DropReentersRegistry { key: done_res, dropped: drop_ran.clone() }]
    });

    assert!(unmap_ran.load(Ordering::SeqCst));
    assert!(drop_ran.load(Ordering::SeqCst), "returned resources must drop after unlocking REGISTRY");
    assert!(
        !is_live(done_res),
        "re-entrant released()+gone() inside Drop must have succeeded cleanly"
    );

    // Non-superseded target must skip calling the unmap closure altogether.
    let mut called_for_cover = false;
    unmap_if_superseded_with(cover, || {
        called_for_cover = true;
    });
    assert!(!called_for_cover);
}

/// `settle` / `map_again` must collect both the remapped resource references and any extra
/// resources returned by `vram::remap_if_unmapped_with_ranges` (cancelled `HeldUnmap::res` and
/// materialized `deferred_real`) and drop all of them strictly after unlocking `REGISTRY`.
#[test]
fn map_again_and_settle_drop_returned_resources_after_unlocking_registry() {
    use std::sync::{atomic::AtomicBool, Arc};

    let _vram_guard = crate::hle::d3d12x::vram::VRAM_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let target = 0x5EED_0002_0001usize;
    let cover = 0x5EED_0002_0003usize;
    let cancelled_res = 0x5EED_0002_0005usize;
    let deferred_real_res = 0x5EED_0002_0007usize;
    let va = 0x7E_0000_0000usize;
    let backing = Backing::Pages(0x5EED_0002);
    let _cleanup = RegistryCleanup(vec![cancelled_res, deferred_real_res, target, cover]);

    {
        let mut g = REGISTRY.lock().unwrap();
        let r = g.get_or_insert_with(Registry::default);
        let now = Instant::now();
        r.place(target, va, (va, va + 4 * MIB), backing, Kind::Target, Desc::default(), now, false, true);
        let out = r.place(
            cover,
            va + MIB,
            (va + MIB, va + 3 * MIB),
            backing,
            Kind::Target,
            Desc::default(),
            now,
            false,
            true,
        );
        assert_eq!(out.victims, vec![target]);
        r.place(
            cancelled_res,
            va + 16 * MIB,
            (va + 16 * MIB, va + 17 * MIB),
            backing,
            Kind::Target,
            Desc::default(),
            now,
            false,
            true,
        );
        r.place(
            deferred_real_res,
            va + 20 * MIB,
            (va + 20 * MIB, va + 21 * MIB),
            backing,
            Kind::Target,
            Desc::default(),
            now,
            false,
            true,
        );
        publish_counts(r, false);
    }

    let target_dropped = Arc::new(AtomicBool::new(false));
    let cancelled_dropped = Arc::new(AtomicBool::new(false));
    let deferred_dropped = Arc::new(AtomicBool::new(false));

    let (held, to_drop) = settle_with(
        |r| r.release(cover),
        |o| {
            assert_eq!(o, target);
            assert!(REGISTRY.try_lock().is_err(), "REGISTRY must stay locked during map_again acquire");
            Some(DropReentersRegistry { key: target, dropped: target_dropped.clone() })
        },
        |res, extra_drop| {
            assert_eq!(res.key, target);
            assert!(
                REGISTRY.try_lock().is_err(),
                "REGISTRY must stay locked during remap_if_unmapped_with_ranges"
            );
            extra_drop.push(DropReentersRegistry {
                key: cancelled_res,
                dropped: cancelled_dropped.clone(),
            });
            extra_drop.push(DropReentersRegistry {
                key: deferred_real_res,
                dropped: deferred_dropped.clone(),
            });
            (crate::hle::d3d12x::vram::RemapOutcome::Mapped, None)
        },
    );

    assert_eq!(held.len(), 1);
    assert_eq!(to_drop.len(), 2);
    assert!(!target_dropped.load(Ordering::SeqCst), "held ref must not drop inside REGISTRY");
    assert!(
        !cancelled_dropped.load(Ordering::SeqCst),
        "cancelled HeldUnmap::res must not drop inside REGISTRY"
    );
    assert!(
        !deferred_dropped.load(Ordering::SeqCst),
        "materialized deferred_real must not drop inside REGISTRY"
    );

    drop(to_drop);
    drop(held);

    assert!(cancelled_dropped.load(Ordering::SeqCst));
    assert!(deferred_dropped.load(Ordering::SeqCst));
    assert!(target_dropped.load(Ordering::SeqCst));
    assert!(!is_live(cancelled_res));
    assert!(!is_live(deferred_real_res));
    assert!(!is_live(target));
}

#[test]
fn unmapped_snapshot_fast_rejects_non_superseded_without_lock_and_fails_closed_on_overflow() {
    let _vram_guard = crate::hle::d3d12x::vram::VRAM_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let mut keys = Vec::new();
    let victim = 0x5EED_0003_0001usize;
    let pending = 0x5EED_0003_0003usize;
    let unrelated = 0x5EED_0003_0005usize;
    let cover = 0x5EED_0003_0007usize;
    keys.extend([victim, pending, unrelated, cover]);

    let va = 0x7F_0000_0000usize;
    let backing = Backing::Pages(0x5EED_0003);
    let _cleanup = RegistryCleanup(keys.clone());
    let epoch_before = crate::hle::d3d12x::vram::local_budget_reclaim_open_epoch();

    {
        let mut g = REGISTRY.lock().unwrap();
        let r = g.get_or_insert_with(Registry::default);
        let now = Instant::now();
        r.place(victim, va, (va, va + 2 * MIB), backing, Kind::Target, Desc::default(), now, false, true);
        let out = r.place(
            cover,
            va + MIB,
            (va + MIB, va + 3 * MIB),
            backing,
            Kind::Target,
            Desc::default(),
            now,
            false,
            true,
        );
        assert_eq!(out.victims, vec![victim]);
        r.place(
            pending,
            va + 8 * MIB,
            (va + 8 * MIB, va + 9 * MIB),
            backing,
            Kind::Target,
            Desc::default(),
            now,
            false,
            true,
        );
        assert!(r.mark_remap_pending(pending, epoch_before));
        r.place(
            unrelated,
            va + 16 * MIB,
            (va + 16 * MIB, va + 17 * MIB),
            backing,
            Kind::Target,
            Desc::default(),
            now,
            false,
            true,
        );
        publish_counts(r, false);

        // Hold `REGISTRY` on this thread while calling `note_use(unrelated)`: if the fast-reject
        // did NOT bypass `REGISTRY.lock()`, this call would immediately self-deadlock.
        let (fast_0, locks_0, _, _) = note_use_stats_snapshot();
        note_use(unrelated);
        let (fast_1, locks_1, _, _) = note_use_stats_snapshot();
        assert_eq!(fast_1, fast_0 + 1, "unrelated resource must fast-reject");
        assert_eq!(locks_1, locks_0, "fast-reject must not acquire REGISTRY.lock()");

        // Both superseded and pending-remap targets MUST remain visible (not fast-rejected).
        assert!(!unmapped_snap_definitely_absent(victim));
        assert!(!unmapped_snap_definitely_absent(pending));
        assert!(unmapped_snap_definitely_absent(unrelated));

        // Simulate `local_reclaim` advancing epoch + remapping `victim` and `pending`.
        let next_ep = epoch_before.saturating_add(1);
        assert!(r.use_again_checked(victim, next_ep).is_some());
        assert!(r.use_again_checked(pending, next_ep).is_some());
        publish_counts(r, false);
        assert!(unmapped_snap_definitely_absent(victim));
        assert!(unmapped_snap_definitely_absent(pending));
    }

    // The exact snapshot alone fails closed for ALL overflow keys. The overflow
    // filter may skip only unrelated keys, so key #65 still remaps via use_again_checked.
    let mut overflow_keys = Vec::with_capacity(65);
    let mut covers = Vec::with_capacity(65);
    {
        let mut g = REGISTRY.lock().unwrap();
        let r = g.get_or_insert_with(Registry::default);
        let now = Instant::now();
        for i in 0..65usize {
            let k = 0x5EED_0004_0000usize + i * 4 + 1;
            let c = 0x5EED_0004_0000usize + i * 4 + 3;
            let base = va + ((32 + i * 4) * MIB);
            r.place(k, base, (base, base + 2 * MIB), backing, Kind::Target, Desc::default(), now, false, true);
            let out = r.place(c, base + MIB, (base + MIB, base + 3 * MIB), backing, Kind::Target, Desc::default(), now, false, true);
            assert!(out.victims.contains(&k));
            overflow_keys.push(k);
            covers.push(c);
        }
        publish_counts(r, false);
        assert!(overflow_keys.iter().all(|&key| !overflow_definitely_absent(key)));
        assert!((1..K64).any(overflow_definitely_absent));
        let (_, _, _, ovf_before) = note_use_stats_snapshot();
        assert!(!unmapped_snap_definitely_absent(unrelated), "overflow > 64 must fail closed to REGISTRY.lock()");
        let (_, _, _, ovf_after) = note_use_stats_snapshot();
        assert!(ovf_after > ovf_before, "overflow check must increment NOTE_USE_OVERFLOWS");
        assert!(!unmapped_snap_definitely_absent(overflow_keys[64]), "key #65 must not be fast-rejected");
        assert!(r.use_again_checked(overflow_keys[64], u64::MAX).is_some(), "key #65 must still remap cleanly");

        // Drain back down to <= 64 unmapped keys restores lock-free fast-reject.
        for (&k, &c) in overflow_keys.iter().zip(covers.iter()) {
            let _ = r.release(k);
            let _ = r.remove(k);
            let _ = r.release(c);
            let _ = r.remove(c);
        }
        publish_counts(r, false);
        assert!(unmapped_snap_definitely_absent(unrelated), "fast-reject resumes once unmapped <= 64");
    }
}

#[test]
fn fast_reject_table_rechecks_publication_between_duplicate_slots() {
    let _guard = crate::hle::d3d12x::vram::VRAM_TEST_LOCK
        .lock().unwrap_or_else(|e| e.into_inner());
    let pending = 0x5EED_0011_0001usize;
    let victim = 0x5EED_0011_0002usize;
    let cover = 0x5EED_0011_0003usize;
    let va = 0x7F_2100_0000usize;
    let _cleanup = RegistryCleanup(vec![pending, victim, cover]);
    let mut batch = TableUses::default();
    batch.note(0);
    assert_eq!(batch.0, 0);
    batch.note(pending);
    batch.note(pending);
    assert_eq!(batch.0, 2);
    {
        let mut guard = REGISTRY.lock().unwrap();
        let r = guard.get_or_insert_with(Registry::default);
        r.place(pending, va, (va, va + MIB), Backing::Pages(0x5EED_0011), Kind::Target,
            Desc::default(), Instant::now(), false, true);
        assert!(r.mark_remap_pending(pending, u64::MAX));
        // A separate superseded key forces the epoch gate open. The pending
        // key must reach use_again_checked but cannot remap for any current epoch.
        r.place(victim, va + 2 * MIB, (va + 2 * MIB, va + 4 * MIB), Backing::Pages(0x5EED_0011),
            Kind::Target, Desc::default(), Instant::now(), false, true);
        let newer = r.place(cover, va + 3 * MIB, (va + 3 * MIB, va + 5 * MIB), Backing::Pages(0x5EED_0011),
            Kind::Target, Desc::default(), Instant::now(), false, true);
        assert!(newer.victims.contains(&victim));
        publish_counts(r, false);
    }
    let before = note_use_stats_snapshot();
    batch.note(pending);
    let after = note_use_stats_snapshot();
    assert_eq!(batch.0, 2, "same key now takes the registry path");
    assert!(after.1 > before.1);
    assert!(is_remap_pending(pending));
    drop(batch);
    assert!(note_use_stats_snapshot().0 >= after.0 + 2);
}

#[test]
fn fast_reject_table_flushes_during_unwind() {
    let _guard = crate::hle::d3d12x::vram::VRAM_TEST_LOCK
        .lock().unwrap_or_else(|e| e.into_inner());
    let before = note_use_stats_snapshot().0;
    let status = std::panic::catch_unwind(|| {
        let _counts = TableUses(46);
        panic!("simulated interruption after 46 rejections");
    });
    assert!(status.is_err());
    assert!(note_use_stats_snapshot().0 >= before + 46);
}

#[test]
fn two_overlapping_placements_used_in_same_submit_do_not_flip_flop() {
    let mut r = Registry::default();
    let va = 0x9000_0000usize;
    let older = 0x1111_0001usize;
    let newer = 0x1111_0002usize;

    r.place(
        older,
        va,
        (va, va + 2 * MIB),
        Backing::Pages(0x5EED_9001),
        Kind::Target,
        Desc::default(),
        Instant::now(),
        false,
        true,
    );
    let placed_newer = r.place(
        newer,
        va + MIB,
        (va + MIB, va + 3 * MIB),
        Backing::Pages(0x5EED_9001),
        Kind::Target,
        Desc::default(),
        Instant::now(),
        false,
        true,
    );
    assert!(placed_newer.victims.contains(&older));
    assert!(r.superseded(older));
    assert!(r.live[&newer].mapped);

    // Same-submit recheck uses older then newer: remapping older leaves newer mapped.
    let under_a = r.use_again_checked(older, u64::MAX).expect("older remaps");
    assert_eq!(under_a, vec![newer]);
    assert!(r.live[&older].mapped);
    assert!(r.live[&newer].mapped);
    assert!(!r.superseded(older));
    assert!(!r.superseded(newer));

    // Re-checking newer and older again does not re-unmap or flip-flop either placement.
    assert!(r.use_again_checked(newer, u64::MAX).is_none());
    assert!(r.use_again_checked(older, u64::MAX).is_none());
    assert!(r.live[&older].mapped);
    assert!(r.live[&newer].mapped);
}

#[test]
fn retain_live_keeps_only_tracked_placements() {
    let _guard = crate::hle::d3d12x::vram::VRAM_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let tracked = 0x5555_0001usize;
    let sampled_only = 0x5555_0002usize;
    let existed = register_for_test(tracked, 0x9100_0000);
    let mut keys = vec![sampled_only, tracked];
    retain_live(&mut keys);
    assert_eq!(keys, vec![tracked]);
    unregister_for_test(tracked, existed);
    let mut keys2 = vec![tracked, sampled_only];
    retain_live(&mut keys2);
    assert!(!keys2.contains(&sampled_only));
}

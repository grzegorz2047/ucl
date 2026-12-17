#![cfg(feature = "t-d3d12x-vram")]
use super::*;

fn top(va: u64, cpu: Vec<u64>, referenced: Vec<u64>, frame: u64) -> Top {
    Top {
        va,
        tiles: Vec::new(),
        cpu,
        referenced,
        nodes: 1,
        stale: false,
        dirty_write: false,
        retry_shift: 0,
        next_retry_frame: 0,
        walking: false,
        frame,
        gen: (0, 0),
        first_valid_frame: None,
        dirty_hits: 0,
        attempts: 0,
        invalidations: 0,
        published_ranges: 0,
        last_lag_us: 0,
    }
}

/// Drive `view_made` + `walk` against a fake reader and an isolated `Reg` (no global state).
fn run_view_made(
    r: &mut Reg,
    va: u64,
    gen: (u64, u64),
    bottoms_cap: usize,
    read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
) -> (bool, Vec<(u64, u64)>) {
    if let Some(tiles) = view_made_lookup(r, va, gen) {
        return (false, tiles);
    }
    let Some((frame, writes)) = begin_walk(r, va) else {
        return (false, Vec::new());
    };
    let s = bvh::walk_scene(read, va, &bvh::Limits::default(), &mut |b| r.bottoms.get(&b).is_none_or(|x| x.stale));
    let mut tiles: Vec<(u64, u64)> = s.top.tiles.iter().chain(s.bottoms.iter().flat_map(|b| &b.tiles)).copied().collect();
    let top_cpu = cpu_tiles_with(va, &s.top.tiles, &s.top.unreadable_tiles, |a| a);
    let bottoms_cpu: Vec<Vec<u64>> = s.bottoms.iter().map(|b| cpu_tiles_with(b.base, &b.tiles, &b.unreadable_tiles, |a| a)).collect();
    let _ = finish_walk(r, va, frame, writes, gen, &s, top_cpu, bottoms_cpu, &mut tiles, bottoms_cap);
    (true, tiles)
}

fn put_u32(buf: &mut [u8], at: usize, words: &[u32]) {
    for (k, w) in words.iter().enumerate() {
        buf[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
    }
}

/// A CPU write in a tile a walk read makes that structure stale – a bottom level's makes the
/// top levels reaching it walked again – and a write elsewhere does nothing; a frame walks
/// `A_FRAME` of them at most, the least lately walked first.
#[test]
fn a_write_where_a_walk_read_walks_it_again_once_a_frame() {
    const T: u64 = 0x10_0000;
    const B: u64 = 0x20_0000;
    let mut r = Reg::default();
    for (k, f) in [(0u64, 5u64), (1, 3), (2, 4)] {
        r.tops.push(top(T + k * 0x100, vec![T / TILE + k], vec![B], f));
        watch(&mut r.watch, &[T / TILE + k], T + k * 0x100, true);
    }
    r.bottoms.insert(B, Bottom { tiles: Vec::new(), cpu: vec![B / TILE, B / TILE + 1], nodes: 9, stale: false, dirty_write: false });
    watch(&mut r.watch, &[B / TILE, B / TILE + 1], B | 1, true);
    mark_written(&mut r, &[(T + 3 * TILE) as usize, (B + 5 * TILE) as usize], 0x1000);
    assert!(r.tops.iter().all(|t| !t.stale) && !r.bottoms[&B].stale, "written elsewhere");
    assert!(due(&mut r).is_empty());
    mark_written(&mut r, &[(T + TILE + 0x3000) as usize], 0x1000);
    assert!(r.tops[1].stale && !r.tops[0].stale && !r.tops[2].stale);
    assert_eq!(due(&mut r), [T + 0x100]);
    r.tops[1].stale = false;
    r.tops[1].dirty_write = false;
    // a page reaching into the bottom level's second tile
    mark_written(&mut r, &[(B + TILE - 0x1000) as usize], 0x2000);
    assert!(r.bottoms[&B].stale);
    assert_eq!(due(&mut r), [T + 0x100, T + 0x200], "all three reach it: two a frame, least lately walked first");
    // a structure walked again where it is no more
    watch(&mut r.watch, &[T / TILE], T, false);
    r.tops[0].stale = false;
    r.tops[0].dirty_write = false;
    mark_written(&mut r, &[T as usize], 0x1000);
    assert!(!r.tops[0].stale);
    assert!(!r.watch.contains_key(&(T / TILE)));
}

/// Codex #2171: valid TLAS -> BLAS with readable header/root box in tile 0 and one child in a
/// different initially-unmapped 64 KiB tile 1. First walk sees child unavailable (not requested
/// in `ask`, but watched in `Reg::watch`). Once ONLY the missing child tile becomes readable and
/// written, the same TLAS VA view re-walks and requests the newly readable child tile.
#[test]
fn partial_blas_unreadable_child_tile_rewalks_when_child_tile_arrives() {
    const TLAS_VA: u64 = 0x1000_0000;
    const BLAS_VA: u64 = 0x2000_0000;
    const CHILD_TILE: u64 = BLAS_VA + TILE;

    // Build a 2-tile BLAS: tile 0 holds header + root box32 pointing to triangle child at offset TILE.
    let mut blas_tile0 = vec![0u8; TILE as usize];
    let blas_root = (bvh::HEADER_BYTES / 8) as u32 | bvh::BOX32;
    let child_id = (TILE / 8) as u32; // type 0 triangle at byte offset TILE
    put_u32(&mut blas_tile0, bvh::ROOT_AT, &[blas_root]);
    put_u32(&mut blas_tile0, bvh::HEADER_BYTES, &[child_id, bvh::INVALID, bvh::INVALID, bvh::INVALID]);

    let mut blas_tile1 = vec![0u8; TILE as usize];
    // Triangle at offset 0 of tile 1 (valid 64-byte leaf)
    put_u32(&mut blas_tile1, 48, &[1, 0, bvh::INVALID, 0x89]);

    // Build a valid TLAS referencing `BLAS_VA` with `blas_root`.
    let inst = bvh::Instance {
        transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        id: 1,
        mask: 0xFF,
        contribution: 0,
        flags: 0,
        blas_address: BLAS_VA,
        blas_root,
        blas_bounds: ([-1.0; 3], [1.0; 3]),
    };
    let mut tlas_tile = bvh::build_top(&[inst]).data;
    tlas_tile.resize(TILE as usize, 0);

    let mut child_mapped = false;
    let mut r = Reg::default();
    let gen = (1, 1);

    // 1. First walk: tile 1 of BLAS is unmapped -> header+root walked, child unreadable.
    let (walked1, tiles1) = run_view_made(&mut r, TLAS_VA, gen, BOTTOMS, &mut |a, out| {
        let mut try_region = |base: u64, data: &[u8]| {
            if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                true
            } else {
                false
            }
        };
        try_region(TLAS_VA, &tlas_tile)
            || try_region(BLAS_VA, &blas_tile0)
            || (child_mapped && try_region(CHILD_TILE, &blas_tile1))
    });
    assert!(walked1, "first view_made must walk");
    assert!(tiles1.contains(&(TLAS_VA, TILE)), "TLAS tile requested");
    assert!(tiles1.contains(&(BLAS_VA, TILE)), "BLAS tile 0 requested");
    assert!(!tiles1.contains(&(CHILD_TILE, TILE)), "unreadable child tile must NOT be requested in ask()");
    assert!(r.watch.contains_key(&(CHILD_TILE / TILE)), "unreadable child tile MUST be watched in Reg::watch");
    assert!(r.bottoms[&BLAS_VA].stale, "incomplete BLAS must remain stale");
    assert!(r.tops[0].stale, "top referencing incomplete BLAS must remain stale");

    // 2. ONLY the missing child tile becomes readable and is written (BLAS header tile 0 untouched).
    child_mapped = true;
    mark_written(&mut r, &[CHILD_TILE as usize], 0x1000);

    // 3. Same VA view (same gen): must re-walk and now request the missing child tile!
    let (walked2, tiles2) = run_view_made(&mut r, TLAS_VA, gen, BOTTOMS, &mut |a, out| {
        let mut try_region = |base: u64, data: &[u8]| {
            if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                true
            } else {
                false
            }
        };
        try_region(TLAS_VA, &tlas_tile)
            || try_region(BLAS_VA, &blas_tile0)
            || (child_mapped && try_region(CHILD_TILE, &blas_tile1))
    });
    assert!(walked2, "same VA view must re-walk after missing child tile is written");
    let covers_child = tiles2.iter().any(|&(at, len)| CHILD_TILE >= at && CHILD_TILE + TILE <= at + len);
    assert!(covers_child, "missing child tile {CHILD_TILE:#x} must now be requested: {tiles2:x?}");
    assert!(!r.bottoms[&BLAS_VA].stale, "complete BLAS must clear stale");
    assert!(!r.tops[0].stale, "top must clear stale once complete");
}

/// Clearing `r.bottoms` when `BOTTOMS` overflows must invalidate every existing `Top` with
/// `!referenced.is_empty()` and mark the current `Top` stale if any cached BLAS was skipped and
/// dropped by the clear.
#[test]
fn bottoms_clear_invalidates_existing_tops_and_current_skipped_bottoms() {
    const TLAS_A: u64 = 0x3000_0000;
    const TLAS_B: u64 = 0x3100_0000;
    const BLAS_1: u64 = 0x4000_0000;
    const BLAS_2: u64 = 0x4100_0000;

    let b1 = bvh::build(&[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], 0);
    let b2 = bvh::build(&[[[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]]], 0);
    let mk_inst = |addr: u64, b: &bvh::Bvh, id: u32| bvh::Instance {
        transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        id,
        mask: 0xFF,
        contribution: 0,
        flags: 0,
        blas_address: addr,
        blas_root: b.root,
        blas_bounds: b.bounds(),
    };
    let mut t_a = bvh::build_top(&[mk_inst(BLAS_1, &b1, 1)]).data;
    t_a.resize(TILE as usize, 0);
    let mut t_b = bvh::build_top(&[mk_inst(BLAS_1, &b1, 1), mk_inst(BLAS_2, &b2, 2)]).data;
    t_b.resize(TILE as usize, 0);
    let mut b1_mem = b1.data.clone();
    b1_mem.resize(TILE as usize, 0);
    let mut b2_mem = b2.data.clone();
    b2_mem.resize(TILE as usize, 0);

    let mut read = |a: u64, out: &mut [u8]| {
        for (base, data) in [(TLAS_A, &t_a), (TLAS_B, &t_b), (BLAS_1, &b1_mem), (BLAS_2, &b2_mem)] {
            if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                return true;
            }
        }
        false
    };

    let mut r = Reg::default();
    // Cap = 1: first walk caches BLAS_1 for TLAS_A cleanly.
    let (w1, _) = run_view_made(&mut r, TLAS_A, (1, 1), 1, &mut read);
    assert!(w1);
    assert!(!r.tops.iter().find(|t| t.va == TLAS_A).unwrap().stale);
    assert!(r.bottoms.contains_key(&BLAS_1));

    // Second walk (TLAS_B references BLAS_1 [already cached, skipped] + BLAS_2 [walked]):
    // `r.bottoms.len() + s.bottoms.len() == 2 > 1` clears `r.bottoms`, dropping BLAS_1!
    let (w2, _) = run_view_made(&mut r, TLAS_B, (1, 1), 1, &mut read);
    assert!(w2);
    assert!(r.tops.iter().find(|t| t.va == TLAS_A).unwrap().stale, "existing top A must be invalidated on bottoms.clear()");
    assert!(r.tops.iter().find(|t| t.va == TLAS_B).unwrap().stale, "current top B must be stale because skipped BLAS_1 was dropped by bottoms.clear()");
}

/// Permanently malformed BVH headers (`bad node id`) must NOT retry every frame, whereas
/// transient unreadable structures back off exponentially instead of retrying every frame.
#[test]
fn malformed_headers_do_not_retry_and_transient_backs_off() {
    const BAD_VA: u64 = 0x5000_0000;
    const UNREAD_VA: u64 = 0x6000_0000;

    let mut bad_mem = vec![0u8; TILE as usize];
    // Root inside header -> "bad node id"
    put_u32(&mut bad_mem, bvh::ROOT_AT, &[0x10 | bvh::BOX32]);

    let mut r = Reg::default();
    let (w_bad, _) = run_view_made(&mut r, BAD_VA, (1, 1), BOTTOMS, &mut |a, out| {
        if a >= BAD_VA && a + out.len() as u64 <= BAD_VA + TILE {
            out.copy_from_slice(&bad_mem[(a - BAD_VA) as usize..][..out.len()]);
            true
        } else {
            false
        }
    });
    assert!(w_bad);
    assert!(!r.tops.iter().find(|t| t.va == BAD_VA).unwrap().stale, "permanently malformed header must not stay stale");
    assert!(due(&mut r).is_empty(), "malformed header must not retry in due()");

    // Transient unreadable header: retries after 1 frame, then backs off to 2 frames, etc.
    let (w_unr, _) = run_view_made(&mut r, UNREAD_VA, (1, 1), BOTTOMS, &mut |_, _| false);
    assert!(w_unr);
    assert_eq!(due(&mut r), vec![UNREAD_VA], "first transient retry eligible on next frame");
    // Simulate a second still-unreadable walk on that frame: backoff increases to 2 frames.
    let (w_unr2, _) = run_view_made(&mut r, UNREAD_VA, (1, 1), BOTTOMS, &mut |_, _| false);
    assert!(w_unr2);
    assert!(due(&mut r).is_empty(), "backoff skips immediate next frame");
    assert_eq!(due(&mut r), vec![UNREAD_VA], "eligible after 2-frame backoff");
}

/// Drive a walk initiated by `due()` (simulating `bvh_tile_demand::frame()` without `mark_written`).
fn run_due_walk(
    r: &mut Reg,
    va: u64,
    gen: (u64, u64),
    bottoms_cap: usize,
    read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
) -> (bvh::Scene, Vec<(u64, u64)>) {
    let (frame, writes) = begin_walk(r, va).expect("top should not already be walking");
    let s = bvh::walk_scene(read, va, &bvh::Limits::default(), &mut |b| r.bottoms.get(&b).is_none_or(|x| x.stale));
    let mut tiles: Vec<(u64, u64)> = s.top.tiles.iter().chain(s.bottoms.iter().flat_map(|b| &b.tiles)).copied().collect();
    let top_cpu = cpu_tiles_with(va, &s.top.tiles, &s.top.unreadable_tiles, |a| a);
    let bottoms_cpu: Vec<Vec<u64>> = s.bottoms.iter().map(|b| cpu_tiles_with(b.base, &b.tiles, &b.unreadable_tiles, |a| a)).collect();
    let _ = finish_walk(r, va, frame, writes, gen, &s, top_cpu, bottoms_cpu, &mut tiles, bottoms_cap);
    (s, tiles)
}

/// Helper verifying that a BLAS box mixing a malformed sibling (`bad_sibling`, zero or nonzero)
/// with an unreadable child tile preserves the `"bad node id"` first-cut diagnostic yet remains
/// transient-incomplete and recovers via `due()` alone once the child tile becomes readable
/// without `mark_written`.
fn assert_mixed_bad_sibling_and_unreadable_child_recovers_via_due(
    bad_sibling: u32,
    expected_cut_before: Option<&'static str>,
    expected_cut_after: Option<&'static str>,
) {
    const TLAS_VA: u64 = 0x7000_0000;
    const BLAS_VA: u64 = 0x8000_0000;
    const CHILD_TILE: u64 = BLAS_VA + TILE;

    let mut blas_tile0 = vec![0u8; TILE as usize];
    let blas_root = (bvh::HEADER_BYTES / 8) as u32 | bvh::BOX32;
    let child_id = (TILE / 8) as u32; // triangle leaf at byte offset TILE
    put_u32(&mut blas_tile0, bvh::ROOT_AT, &[blas_root]);
    put_u32(&mut blas_tile0, bvh::HEADER_BYTES, &[bad_sibling, child_id, bvh::INVALID, bvh::INVALID]);

    let mut blas_tile1 = vec![0u8; TILE as usize];
    put_u32(&mut blas_tile1, 48, &[1, 0, bvh::INVALID, 0x89]);

    let inst = bvh::Instance {
        transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        id: 1,
        mask: 0xFF,
        contribution: 0,
        flags: 0,
        blas_address: BLAS_VA,
        blas_root,
        blas_bounds: ([-1.0; 3], [1.0; 3]),
    };
    let mut tlas_tile = bvh::build_top(&[inst]).data;
    tlas_tile.resize(TILE as usize, 0);

    let mut child_mapped = false;
    let mut r = Reg::default();
    let gen = (1, 1);

    let do_walk = |r: &mut Reg, mapped: bool| {
        run_due_walk(r, TLAS_VA, gen, BOTTOMS, &mut |a, out| {
            let mut try_region = |base: u64, data: &[u8]| {
                if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                    out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                    true
                } else {
                    false
                }
            };
            try_region(TLAS_VA, &tlas_tile)
                || try_region(BLAS_VA, &blas_tile0)
                || (mapped && try_region(CHILD_TILE, &blas_tile1))
        })
    };

    // 1. First walk: bad sibling hits "bad node id" first, while child tile is unreadable.
    let (s1, tiles1) = do_walk(&mut r, child_mapped);
    assert_eq!(s1.bottoms.len(), 1);
    assert_eq!(s1.bottoms[0].cut, expected_cut_before, "first-cut diagnostic must remain preserved");
    assert!(!s1.bottoms[0].unreadable_tiles.is_empty(), "unreadable child tile must be recorded");
    assert!(!tiles1.contains(&(CHILD_TILE, TILE)), "unreadable child tile must not be requested");
    assert!(r.bottoms[&BLAS_VA].stale, "mixed-cut BLAS with unreadable tile must stay stale");
    assert!(r.tops[0].stale, "top referencing mixed-cut BLAS must stay stale");

    // 2. Child tile becomes readable WITHOUT calling `mark_written`.
    child_mapped = true;
    let scheduled = due(&mut r);
    assert_eq!(scheduled, vec![TLAS_VA], "due() alone must retry mixed-cut structure");

    // 3. Re-walk initiated by due() recovers the child tile and clears stale.
    let (s2, tiles2) = do_walk(&mut r, child_mapped);
    assert_eq!(s2.bottoms[0].cut, expected_cut_after, "malformed sibling diagnostic still intact");
    assert!(s2.bottoms[0].unreadable_tiles.is_empty(), "child tile is now readable");
    let covers_child = tiles2.iter().any(|&(at, len)| CHILD_TILE >= at && CHILD_TILE + TILE <= at + len);
    assert!(covers_child, "recovered child tile {CHILD_TILE:#x} must now be requested: {tiles2:x?}");
    assert!(!r.bottoms[&BLAS_VA].stale, "BLAS must clear stale once unreadable tiles are resolved");
    assert!(!r.tops[0].stale, "top must clear stale once unreadable tiles are resolved");
    assert!(due(&mut r).is_empty(), "no further retries after child tile recovery");
}

#[test]
fn mixed_zero_sibling_and_unreadable_child_recovers_via_due_without_mark_written() {
    // Child slot `0` in BOX32 is skipped as an unused slot (no spurious "bad node id" cut), so
    // the genuine "node unreadable" cut is surfaced first and clears completely once mapped.
    assert_mixed_bad_sibling_and_unreadable_child_recovers_via_due(0, Some("node unreadable"), None);
}

#[test]
fn mixed_nonzero_malformed_sibling_and_unreadable_child_recovers_via_due_without_mark_written() {
    // Nonzero malformed child id (offset inside header: 0x10 | BOX32) so filtering 0 alone cannot mask it.
    assert_mixed_bad_sibling_and_unreadable_child_recovers_via_due(
        0x10 | bvh::BOX32,
        Some("bad node id"),
        Some("bad node id"),
    );
}

/// Top-level mixed cut (`[malformed_nonzero, unreadable_instance, INVALID, INVALID]`) must also
/// stay transient-incomplete via `!r.unreadable_tiles.is_empty()` and recover via `due()` alone.
#[test]
fn top_level_mixed_cut_recovers_via_due_without_mark_written() {
    const TLAS_VA: u64 = 0x7500_0000;
    const INST_TILE: u64 = TLAS_VA + TILE;
    const BLAS_VA: u64 = 0x8500_0000;

    let b = bvh::build(&[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], 0);
    let mut blas_mem = b.data.clone();
    blas_mem.resize(TILE as usize, 0);

    let mut tlas_tile0 = vec![0u8; TILE as usize];
    let top_root = (bvh::HEADER_BYTES / 8) as u32 | bvh::BOX32;
    let bad_sibling = 0x10 | bvh::BOX32; // nonzero malformed sibling
    let inst_id = (TILE / 8) as u32 | bvh::INSTANCE;
    put_u32(&mut tlas_tile0, bvh::ROOT_AT, &[top_root]);
    put_u32(&mut tlas_tile0, bvh::HEADER_BYTES, &[bad_sibling, inst_id, bvh::INVALID, bvh::INVALID]);

    let mut tlas_tile1 = vec![0u8; TILE as usize];
    // Instance node at offset 0 of tile 1 pointing to BLAS_VA.
    put_u32(&mut tlas_tile1, 56, &[b.root, (BLAS_VA >> 8) as u32]);

    let mut inst_mapped = false;
    let mut r = Reg::default();
    let gen = (1, 1);

    let do_walk = |r: &mut Reg, mapped: bool| {
        run_due_walk(r, TLAS_VA, gen, BOTTOMS, &mut |a, out| {
            let mut try_region = |base: u64, data: &[u8]| {
                if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                    out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                    true
                } else {
                    false
                }
            };
            try_region(TLAS_VA, &tlas_tile0)
                || (mapped && try_region(INST_TILE, &tlas_tile1))
                || try_region(BLAS_VA, &blas_mem)
        })
    };

    let (s1, _) = do_walk(&mut r, inst_mapped);
    assert_eq!(s1.top.cut, Some("bad node id"));
    assert!(!s1.top.unreadable_tiles.is_empty());
    assert!(r.tops[0].stale, "top with mixed cut + unreadable child must stay stale");

    inst_mapped = true;
    assert_eq!(due(&mut r), vec![TLAS_VA], "due() alone must retry top-level mixed cut");

    let (s2, tiles2) = do_walk(&mut r, inst_mapped);
    assert!(s2.top.unreadable_tiles.is_empty());
    assert!(tiles2.iter().any(|&(at, len)| INST_TILE >= at && INST_TILE + TILE <= at + len));
    assert!(tiles2.iter().any(|&(at, len)| BLAS_VA >= at && BLAS_VA + TILE <= at + len));
    assert!(!r.tops[0].stale);
}

/// Batch `mark_written` propagation must:
/// (a) mark BOTH tops sharing a dirty bottom stale and reset their backoff/retry state immediately,
/// (b) leave an unrelated top currently in backoff untouched (not prematurely woken or retry-reset).
#[test]
fn batch_mark_written_propagates_to_shared_tops_without_waking_unrelated_backoff_top() {
    const TOP_A: u64 = 0x9000_0000;
    const TOP_B: u64 = 0x9100_0000;
    const TOP_UNRELATED: u64 = 0x9200_0000;
    const BLAS_SHARED: u64 = 0xA000_0000;
    const BLAS_UNRELATED: u64 = 0xA100_0000;

    let mut r = Reg { frame: 10, ..Default::default() };

    let mut top_a = top(TOP_A, vec![TOP_A / TILE], vec![BLAS_SHARED], 5);
    top_a.stale = false;
    top_a.retry_shift = 3;
    top_a.next_retry_frame = 50;

    let mut top_b = top(TOP_B, vec![TOP_B / TILE], vec![BLAS_SHARED], 6);
    top_b.stale = true;
    top_b.dirty_write = false;
    top_b.retry_shift = 4;
    top_b.next_retry_frame = 80;

    let mut top_unrelated = top(TOP_UNRELATED, vec![TOP_UNRELATED / TILE], vec![BLAS_UNRELATED], 7);
    top_unrelated.stale = true;
    top_unrelated.dirty_write = false;
    top_unrelated.retry_shift = 3;
    top_unrelated.next_retry_frame = 99;

    r.tops.push(top_a);
    r.tops.push(top_b);
    r.tops.push(top_unrelated);

    r.bottoms.insert(
        BLAS_SHARED,
        Bottom { tiles: Vec::new(), cpu: vec![BLAS_SHARED / TILE], nodes: 4, stale: false, dirty_write: false },
    );
    // Unrelated bottom is transiently incomplete (stale = true, dirty_write = false).
    r.bottoms.insert(
        BLAS_UNRELATED,
        Bottom { tiles: Vec::new(), cpu: vec![BLAS_UNRELATED / TILE], nodes: 2, stale: true, dirty_write: false },
    );
    watch(&mut r.watch, &[BLAS_SHARED / TILE], BLAS_SHARED | 1, true);
    watch(&mut r.watch, &[BLAS_UNRELATED / TILE], BLAS_UNRELATED | 1, true);

    mark_written(&mut r, &[BLAS_SHARED as usize], 0x1000);

    let a = r.tops.iter().find(|t| t.va == TOP_A).unwrap();
    let b = r.tops.iter().find(|t| t.va == TOP_B).unwrap();
    let u = r.tops.iter().find(|t| t.va == TOP_UNRELATED).unwrap();

    // (a) Both tops sharing BLAS_SHARED must be marked stale, dirty_write, and retry-reset immediately.
    assert!(a.stale && a.dirty_write && a.retry_shift == 0 && a.next_retry_frame == 0);
    assert!(b.stale && b.dirty_write && b.retry_shift == 0 && b.next_retry_frame == 0);

    // (b) Unrelated top in backoff must NOT be woken or have its backoff state reset.
    assert!(u.stale, "unrelated top remains stale while in backoff");
    assert!(!u.dirty_write, "unrelated top must not be marked dirty_write");
    assert_eq!(u.retry_shift, 3, "unrelated top retry_shift must not be reset");
    assert_eq!(u.next_retry_frame, 99, "unrelated top next_retry_frame must not be reset");

    // `due()` should schedule only TOP_A and TOP_B, never TOP_UNRELATED.
    assert_eq!(due(&mut r), vec![TOP_A, TOP_B]);
}

/// Dirty notification arriving mid-walk must re-arm the top cleanly (`stale=true, dirty_write=true`,
/// incremented `invalidations` and `dirty_hits`), retain valid coverage, and settle clean once the
/// follow-up retry walk finishes without concurrent writes.
#[test]
fn mid_walk_dirty_notification_rearms_cleanly_and_records_telemetry() {
    const TLAS_VA: u64 = 0xB000_0000;
    const BLAS_VA: u64 = 0xC000_0000;

    let blas = bvh::build(&[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], 0);
    let inst = bvh::Instance {
        transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        id: 1,
        mask: 0xFF,
        contribution: 0,
        flags: 0,
        blas_address: BLAS_VA,
        blas_root: blas.root,
        blas_bounds: blas.bounds(),
    };
    let mut tlas_mem = bvh::build_top(&[inst]).data;
    tlas_mem.resize(TILE as usize, 0);
    let mut blas_mem = blas.data;
    blas_mem.resize(TILE as usize, 0);

    let mut read = |a: u64, out: &mut [u8]| {
        for (base, data) in [(TLAS_VA, &tlas_mem), (BLAS_VA, &blas_mem)] {
            if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                return true;
            }
        }
        false
    };

    let mut r = Reg::default();
    let (w0, _) = run_view_made(&mut r, TLAS_VA, (1, 1), BOTTOMS, &mut read);
    assert!(w0);
    assert!(!r.tops[0].stale && r.tops[0].first_valid_frame == Some(0));
    assert_eq!(r.tops[0].invalidations, 0);

    // Begin a second walk and deliver a dirty notification to TLAS_VA while `walking == true`.
    let (frame1, writes1) = begin_walk(&mut r, TLAS_VA).expect("begin_walk");
    let s1 = bvh::walk_scene(&mut read, TLAS_VA, &bvh::Limits::default(), &mut |b| {
        r.bottoms.get(&b).is_none_or(|x| x.stale)
    });
    mark_written(&mut r, &[TLAS_VA as usize], 0x1000);
    let mut tiles1: Vec<(u64, u64)> = s1.top.tiles.iter().chain(s1.bottoms.iter().flat_map(|b| &b.tiles)).copied().collect();
    let top_cpu1 = cpu_tiles_with(TLAS_VA, &s1.top.tiles, &s1.top.unreadable_tiles, |a| a);
    let bottoms_cpu1: Vec<Vec<u64>> = s1.bottoms.iter().map(|b| cpu_tiles_with(b.base, &b.tiles, &b.unreadable_tiles, |a| a)).collect();
    let (_, _, inv1, tt1) = finish_walk_checked(
        &mut r,
        TLAS_VA,
        frame1,
        writes1,
        (1, 1),
        GenChange::None,
        42,
        &s1,
        top_cpu1,
        bottoms_cpu1,
        &mut tiles1,
        BOTTOMS,
    );
    assert!(inv1, "mid-walk dirty write must invalidate the in-flight walk");
    assert!(tiles1.is_empty(), "invalidated walk retains prior coverage without emitting torn asks");
    assert!(r.tops[0].stale && r.tops[0].dirty_write && !r.tops[0].walking);
    assert_eq!(r.tops[0].invalidations, 1);
    assert_eq!(r.tops[0].dirty_hits, 1);
    assert_eq!(r.tops[0].last_lag_us, 42);
    assert_eq!(tt1.expect("telemetry").invalidations, 1);

    // Follow-up walk scheduled via `due()` completes cleanly and clears `stale`/`dirty_write`.
    assert_eq!(due(&mut r), vec![TLAS_VA]);
    let (_, tiles2) = run_due_walk(&mut r, TLAS_VA, (1, 1), BOTTOMS, &mut read);
    assert!(tiles2.contains(&(TLAS_VA, TILE)));
    assert!(!r.tops[0].stale && !r.tops[0].dirty_write);
    assert!(due(&mut r).is_empty());
}

#[test]
fn canonical_bvh_parity_sorts_normalizes_relocation_includes_cached_bottoms_and_matches_sync_vs_async() {
    // 1. Default flag policy: `UCL_BVH_PARITY_LOG` defaults to `false` (opt-in only).
    assert!(!parse_parity_log_enabled(None));
    assert!(!parse_parity_log_enabled(Some("")));
    assert!(!parse_parity_log_enabled(Some("0")));
    assert!(!parse_parity_log_enabled(Some("false")));
    assert!(parse_parity_log_enabled(Some("1")));
    assert!(parse_parity_log_enabled(Some("true")));
    assert!(parse_parity_log_enabled(Some("on")));

    // 2. Build equivalent sync and relocated async registries with reversed BLAS insertion order
    //    and non-coalesced tile run inputs (including multi-tile BLAS and cached bottoms).
    const VIEW_BASE_SYNC: u64 = 0x1_0000_0000;
    const VIEW_BASE_ASYNC: u64 = 0x5_0000_0000;
    const TLAS_OFF: u64 = 0x100_0000;
    const BLAS_A_OFF: u64 = 0x200_0000;
    const BLAS_B_OFF: u64 = 0x240_0000;

    let mut reg_sync = Reg::default();
    let tlas_sync = VIEW_BASE_SYNC + TLAS_OFF;
    let blas_a_sync = VIEW_BASE_SYNC + BLAS_A_OFF;
    let blas_b_sync = VIEW_BASE_SYNC + BLAS_B_OFF;
    let mut top_sync = top(tlas_sync, vec![tlas_sync / TILE], vec![blas_b_sync, blas_a_sync], 10);
    top_sync.tiles = vec![(tlas_sync + TILE, TILE), (tlas_sync, TILE)];
    top_sync.nodes = 3 + 5 + 9; // top_nodes=3, blas_a=5, blas_b=9
    top_sync.gen = (1, 1);
    reg_sync.tops.push(top_sync);
    reg_sync.bottom_map_gen.insert(blas_b_sync, 1);
    reg_sync.bottom_map_gen.insert(blas_a_sync, 1);
    reg_sync.bottoms.insert(
        blas_b_sync,
        Bottom {
            // Unsorted adjacent + disjoint runs must coalesce to [(0, 2*TILE), (4*TILE, TILE)].
            tiles: vec![(blas_b_sync + 4 * TILE, TILE), (blas_b_sync + TILE, TILE), (blas_b_sync, TILE)],
            cpu: vec![blas_b_sync / TILE],
            nodes: 9,
            stale: false,
            dirty_write: false,
        },
    );
    reg_sync.bottoms.insert(
        blas_a_sync,
        Bottom {
            tiles: vec![(blas_a_sync, TILE)],
            cpu: vec![blas_a_sync / TILE],
            nodes: 5,
            stale: false,
            dirty_write: false,
        },
    );

    let mut reg_async = Reg::default();
    let tlas_async = VIEW_BASE_ASYNC + TLAS_OFF;
    let blas_a_async = VIEW_BASE_ASYNC + BLAS_A_OFF;
    let blas_b_async = VIEW_BASE_ASYNC + BLAS_B_OFF;
    let mut top_async = top(tlas_async, vec![tlas_async / TILE], vec![blas_a_async, blas_b_async], 12);
    top_async.tiles = vec![(tlas_async, 2 * TILE)];
    top_async.nodes = 3 + 5 + 9;
    top_async.gen = (2, 1);
    reg_async.tops.push(top_async);
    reg_async.bottom_map_gen.insert(blas_a_async, 2);
    reg_async.bottom_map_gen.insert(blas_b_async, 2);
    reg_async.bottoms.insert(
        blas_a_async,
        Bottom {
            tiles: vec![(blas_a_async, TILE)],
            cpu: vec![blas_a_async / TILE],
            nodes: 5,
            stale: false,
            dirty_write: false,
        },
    );
    reg_async.bottoms.insert(
        blas_b_async,
        Bottom {
            tiles: vec![(blas_b_async, 2 * TILE), (blas_b_async + 4 * TILE, TILE)],
            cpu: vec![blas_b_async / TILE],
            nodes: 9,
            stale: false,
            dirty_write: false,
        },
    );

    // Sync with BLAS_A cached (not in `walked_bottoms`) and BLAS_B freshly walked.
    let walked_sync: HashSet<u64> = [blas_b_sync].into_iter().collect();
    let p_sync = capture_canonical_parity(
        &reg_sync,
        tlas_sync,
        WalkMode::Sync,
        10,
        10,
        1,
        (1, 1),
        VIEW_BASE_SYNC,
        &walked_sync,
        false,
    )
    .expect("sync parity snapshot");

    // Async relocated by +0x4_0000_0000 with both BLASes freshly walked and opposite insertion order.
    let walked_async: HashSet<u64> = [blas_a_async, blas_b_async].into_iter().collect();
    let p_async = capture_canonical_parity(
        &reg_async,
        tlas_async,
        WalkMode::Async,
        12,
        12,
        7,
        (2, 1),
        VIEW_BASE_ASYNC,
        &walked_async,
        false,
    )
    .expect("async parity snapshot");

    // Canonical sorting + relocation normalization + cached-bottom inclusion.
    assert_eq!(p_sync.tlas_rel, TLAS_OFF);
    assert_eq!(p_async.tlas_rel, TLAS_OFF);
    assert_eq!(p_sync.top_rel_tiles, vec![(0, 2 * TILE)]);
    assert_eq!(p_async.top_rel_tiles, vec![(0, 2 * TILE)]);
    assert_eq!(p_sync.blases.len(), 2);
    assert_eq!(p_sync.blases[0].rel_va, BLAS_A_OFF);
    assert_eq!(p_sync.blases[1].rel_va, BLAS_B_OFF);
    assert!(p_sync.blases[0].cached, "cached BLAS_A must be included and tagged cached");
    assert!(!p_sync.blases[1].cached, "freshly walked BLAS_B must be tagged walked");
    assert_eq!(p_sync.blases[0].rel_tiles, vec![(0, TILE)]);
    assert_eq!(p_sync.blases[1].rel_tiles, vec![(0, 2 * TILE), (4 * TILE, TILE)]);
    assert_eq!(p_async.blases[0].rel_va, BLAS_A_OFF);
    assert_eq!(p_async.blases[1].rel_va, BLAS_B_OFF);
    assert_eq!(p_sync.digest, p_async.digest, "equivalent sync/async sets must yield identical FNV-1a digest");
    assert_eq!(p_sync.layout_digest, p_async.layout_digest);
    assert!(p_sync.valid && p_sync.stale_reason == "none" && p_sync.invalidations == 0);
    assert!(p_async.valid && p_async.stale_reason == "none" && p_async.invalidations == 0);

    // Log formatting contains mode, validity, blas_count, digests, cached count, part, and sorted BLAS entries.
    let sync_lines = format_parity_log_lines(&p_sync);
    let async_lines = format_parity_log_lines(&p_async);
    assert_eq!(sync_lines.len(), 1);
    assert_eq!(async_lines.len(), 1);
    let sync_line = &sync_lines[0];
    let async_line = &async_lines[0];
    assert!(sync_line.contains("mode=sync") && sync_line.contains("valid=true") && sync_line.contains("stale_reason=none") && sync_line.contains("blas_count=2") && sync_line.contains("cached_blas=1") && sync_line.contains("part=1/1"));
    assert!(async_line.contains("mode=async") && async_line.contains("valid=true") && async_line.contains("blas_count=2") && async_line.contains("cached_blas=0") && async_line.contains("part=1/1"));
    assert!(sync_line.contains(&format!("digest={:016x}", p_sync.digest)));
    assert!(async_line.contains(&format!("digest={:016x}", p_async.digest)));
    let pos_a = sync_line.find("0x2000000:5:c:(0x0+0x10000)").expect("canonical BLAS_A entry");
    let pos_b = sync_line.find("0x2400000:9:w:(0x0+0x20000,0x40000+0x10000)").expect("canonical BLAS_B entry");
    assert!(pos_a < pos_b, "BLAS entries must appear in canonical sorted order");

    // 3. Missing a single tile in a BLAS changes BOTH `digest` and `layout_digest`.
    reg_async.bottoms.get_mut(&blas_b_async).unwrap().tiles.pop();
    let p_missing_tile = capture_canonical_parity(
        &reg_async,
        tlas_async,
        WalkMode::Async,
        13,
        13,
        8,
        (2, 1),
        VIEW_BASE_ASYNC,
        &walked_async,
        false,
    )
    .expect("mutated async parity");
    assert_ne!(p_missing_tile.digest, p_sync.digest);
    assert_ne!(p_missing_tile.layout_digest, p_sync.layout_digest);

    // 4. Shifting one BLAS inside the same view window changes `digest` while keeping `layout_digest`.
    let shifted_b = VIEW_BASE_ASYNC + 0x300_0000;
    let moved_bottom = Bottom {
        tiles: vec![(shifted_b, 2 * TILE), (shifted_b + 4 * TILE, TILE)],
        cpu: vec![shifted_b / TILE],
        nodes: 9,
        stale: false,
        dirty_write: false,
    };
    reg_async.tops[0].referenced = vec![blas_a_async, shifted_b];
    reg_async.bottoms.remove(&blas_b_async);
    reg_async.bottom_map_gen.insert(shifted_b, 2);
    reg_async.bottoms.insert(shifted_b, moved_bottom);
    let p_shifted = capture_canonical_parity(
        &reg_async,
        tlas_async,
        WalkMode::Async,
        14,
        14,
        9,
        (2, 1),
        VIEW_BASE_ASYNC,
        &HashSet::new(),
        false,
    )
    .expect("shifted BLAS parity");
    assert_ne!(p_shifted.digest, p_sync.digest);
    assert_eq!(p_shifted.layout_digest, p_sync.layout_digest);

    // 5. Log throttling emits on first walk, suppresses identical `(digest, valid, stale_reason)`
    //    within heartbeat, emits on digest change, and re-emits after heartbeat frames.
    let mut last = HashMap::new();
    assert!(should_emit_parity_log(&mut last, tlas_sync, 10, p_sync.digest, true, "none"));
    assert!(!should_emit_parity_log(&mut last, tlas_sync, 11, p_sync.digest, true, "none"));
    assert!(!should_emit_parity_log(&mut last, tlas_sync, 69, p_sync.digest, true, "none"));
    assert!(should_emit_parity_log(&mut last, tlas_sync, 70, p_sync.digest, true, "none"));
    assert!(should_emit_parity_log(&mut last, tlas_sync, 71, p_missing_tile.digest, true, "none"));
}

#[test]
fn bvh_parity_emits_on_validity_transitions_and_chunks_over_512_blases_losslessly() {
    const VIEW_BASE: u64 = 0x2_0000_0000;
    const TLAS_OFF: u64 = 0x100_0000;
    const TLAS_VA: u64 = VIEW_BASE + TLAS_OFF;
    const BLAS_COUNT: usize = 600;

    // 1. Build a TLAS referencing 600 BLASes (> 512) inserted in reverse order.
    let mut r = Reg::default();
    let mut refs = Vec::with_capacity(BLAS_COUNT);
    for i in (0..BLAS_COUNT).rev() {
        let blas_va = VIEW_BASE + 0x200_0000 + (i as u64) * (2 * TILE);
        refs.push(blas_va);
        r.bottom_map_gen.insert(blas_va, 1);
        r.bottoms.insert(
            blas_va,
            Bottom {
                tiles: vec![(blas_va, TILE)],
                cpu: vec![blas_va / TILE],
                nodes: 3 + (i as u64 % 5),
                stale: false,
                dirty_write: false,
            },
        );
    }
    let total_bottom_nodes: u64 = r.bottoms.values().map(|b| b.nodes).sum();
    let mut t = top(TLAS_VA, vec![TLAS_VA / TILE], refs, 100);
    t.tiles = vec![(TLAS_VA, TILE)];
    t.nodes = 11 + total_bottom_nodes;
    t.gen = (1, 1);
    r.tops.push(t);

    // 2. Capture valid snapshot and verify complete un-truncated chunked output covering all 600 BLASes.
    let p_valid = capture_canonical_parity(
        &r,
        TLAS_VA,
        WalkMode::Async,
        100,
        100,
        55,
        (1, 1),
        VIEW_BASE,
        &HashSet::new(),
        false,
    )
    .expect("valid 600-BLAS parity");
    assert!(p_valid.valid);
    assert_eq!(p_valid.stale_reason, "none");
    assert_eq!(p_valid.invalidations, 0);
    assert_eq!(p_valid.blases.len(), BLAS_COUNT);

    let lines = format_parity_log_lines(&p_valid);
    let expected_parts = BLAS_COUNT.div_ceil(PARITY_LOG_BLASES_PER_LINE);
    assert_eq!(lines.len(), expected_parts, "600 BLASes must chunk across {expected_parts} lines");
    assert!(lines[0].contains("valid=true stale_reason=none invalidated=false invalidations=0 blas_count=600"));
    assert!(lines[0].contains("cached_blas=600"));

    let digest_tag = format!("digest={:016x}", p_valid.digest);
    let mut reconstructed: Vec<String> = Vec::with_capacity(BLAS_COUNT);
    for (idx, line) in lines.iter().enumerate() {
        let part_num = idx + 1;
        assert!(line.starts_with("D3D12.X: bvh_parity "));
        assert!(line.contains("mode=async"));
        assert!(line.contains("frame=100"));
        assert!(line.contains("present=100"));
        assert!(line.contains("walk=55"));
        assert!(line.contains(&format!("tlas_rel={TLAS_OFF:#x}")));
        assert!(line.contains("valid=true"));
        assert!(line.contains("blas_count=600"));
        assert!(line.contains(&digest_tag));
        assert!(line.contains(&format!("part={part_num}/{expected_parts}")));
        assert!(!line.contains("...+"), "parity output must never truncate BLAS entries");

        let start = line.find("blases=[").expect("blases field") + "blases=[".len();
        let end = line.rfind(']').expect("closing bracket");
        let body = &line[start..end];
        assert!(!body.is_empty());
        reconstructed.extend(body.split(';').map(str::to_string));
    }
    assert_eq!(reconstructed.len(), BLAS_COUNT, "chunked lines must reconstruct all 600 BLASes losslessly");
    for (i, entry) in reconstructed.iter().enumerate() {
        let expected_rel_va = 0x200_0000 + (i as u64) * (2 * TILE);
        let expected_nodes = 3 + (i as u64 % 5);
        let expected = format!("{expected_rel_va:#x}:{expected_nodes}:c:(0x0+0x10000)");
        assert_eq!(entry, &expected, "mismatch at canonical BLAS index {i}");
    }

    // 3. Validity transitions (`valid=true -> valid=false -> valid=true`) with IDENTICAL digest
    //    MUST trigger parity emission immediately instead of being suppressed by digest dedup.
    r.tops[0].stale = true;
    r.tops[0].invalidations = 1;
    let p_invalid = capture_canonical_parity(
        &r,
        TLAS_VA,
        WalkMode::Async,
        101,
        101,
        56,
        (1, 1),
        VIEW_BASE,
        &HashSet::new(),
        true,
    )
    .expect("invalidated parity");
    assert_eq!(p_invalid.digest, p_valid.digest, "identical digest across invalidation");
    assert!(!p_invalid.valid);
    assert_eq!(p_invalid.stale_reason, "invalidated");
    assert_eq!(p_invalid.invalidations, 1);
    let invalid_lines = format_parity_log_lines(&p_invalid);
    assert!(invalid_lines[0].contains("valid=false stale_reason=invalidated invalidated=true invalidations=1 blas_count=600"));

    let p_top_stale = capture_canonical_parity(
        &r,
        TLAS_VA,
        WalkMode::Async,
        102,
        102,
        57,
        (1, 1),
        VIEW_BASE,
        &HashSet::new(),
        false,
    )
    .expect("top_stale parity");
    assert_eq!(p_top_stale.digest, p_valid.digest);
    assert!(!p_top_stale.valid);
    assert_eq!(p_top_stale.stale_reason, "top_stale");

    r.tops[0].stale = false;
    let p_regained = capture_canonical_parity(
        &r,
        TLAS_VA,
        WalkMode::Async,
        103,
        103,
        58,
        (1, 1),
        VIEW_BASE,
        &HashSet::new(),
        false,
    )
    .expect("regained valid parity");
    assert_eq!(p_regained.digest, p_valid.digest);
    assert!(p_regained.valid);
    assert_eq!(p_regained.stale_reason, "none");
    assert_eq!(p_regained.invalidations, 1);

    let mut last = HashMap::new();
    // Initial valid emission.
    assert!(should_emit_parity_log(&mut last, TLAS_VA, 100, p_valid.digest, p_valid.valid, p_valid.stale_reason));
    // Repeated valid with same digest suppressed within heartbeat.
    assert!(!should_emit_parity_log(&mut last, TLAS_VA, 100, p_valid.digest, p_valid.valid, p_valid.stale_reason));
    // Transition valid=true -> valid=false (invalidated) with identical digest MUST emit.
    assert!(should_emit_parity_log(&mut last, TLAS_VA, 101, p_invalid.digest, p_invalid.valid, p_invalid.stale_reason));
    // Repeated invalidated with same digest suppressed within heartbeat.
    assert!(!should_emit_parity_log(&mut last, TLAS_VA, 101, p_invalid.digest, p_invalid.valid, p_invalid.stale_reason));
    // Stale reason change (`invalidated` -> `top_stale`) with identical digest MUST emit.
    assert!(should_emit_parity_log(&mut last, TLAS_VA, 102, p_top_stale.digest, p_top_stale.valid, p_top_stale.stale_reason));
    // Transition valid=false -> valid=true (regained validity) with identical digest MUST emit.
    assert!(should_emit_parity_log(&mut last, TLAS_VA, 103, p_regained.digest, p_regained.valid, p_regained.stale_reason));
    // Steady valid afterward suppressed again until heartbeat.
    assert!(!should_emit_parity_log(&mut last, TLAS_VA, 104, p_regained.digest, p_regained.valid, p_regained.stale_reason));
}

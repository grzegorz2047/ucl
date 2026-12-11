use super::*;

fn top(va: u64, cpu: Vec<u64>, referenced: Vec<u64>, frame: u64) -> Top {
    Top { va, tiles: Vec::new(), cpu, referenced, stale: false, walking: false, frame, gen: (0, 0) }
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
    r.bottoms.insert(B, Bottom { tiles: Vec::new(), cpu: vec![B / TILE, B / TILE + 1], nodes: 9, stale: false });
    watch(&mut r.watch, &[B / TILE, B / TILE + 1], B | 1, true);
    mark_written(&mut r, &[(T + 3 * TILE) as usize, (B + 5 * TILE) as usize], 0x1000);
    assert!(r.tops.iter().all(|t| !t.stale) && !r.bottoms[&B].stale, "written elsewhere");
    assert!(due(&mut r).is_empty());
    mark_written(&mut r, &[(T + TILE + 0x3000) as usize], 0x1000);
    assert!(r.tops[1].stale && !r.tops[0].stale && !r.tops[2].stale);
    assert_eq!(due(&mut r), [T + 0x100]);
    r.tops[1].stale = false;
    // a page reaching into the bottom level's second tile
    mark_written(&mut r, &[(B + TILE - 0x1000) as usize], 0x2000);
    assert!(r.bottoms[&B].stale);
    assert_eq!(due(&mut r), [T + 0x100, T + 0x200], "all three reach it: two a frame, least lately walked first");
    // a structure walked again where it is no more
    watch(&mut r.watch, &[T / TILE], T, false);
    r.tops[0].stale = false;
    mark_written(&mut r, &[T as usize], 0x1000);
    assert!(!r.tops[0].stale);
    assert!(!r.watch.contains_key(&(T / TILE)));
}

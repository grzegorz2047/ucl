use super::*;

pub fn rng(seed: u64) -> impl FnMut(f32, f32) -> f32 {
    let mut s = seed;
    move |lo, hi| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        lo + (hi - lo) * ((s >> 40) as f32 / (1u64 << 24) as f32)
    }
}

pub fn random_tris(n: usize, seed: u64) -> Vec<Triangle> {
    let mut r = rng(seed);
    (0..n)
        .map(|_| {
            let c = [r(-8.0, 8.0), r(-8.0, 8.0), r(-8.0, 8.0)];
            [0; 3].map(|_| [0, 1, 2].map(|a| c[a] + r(-1.5, 1.5)))
        })
        .collect()
}

/// the console builder's worst-case size (tests/console_dlls_e2e.rs) without the parent pointers
fn console_nodes_bound(n: usize, leaf: usize) -> usize {
    HEADER_BYTES + n * leaf + (n.max(2) - 1) * BOX_BYTES
}

#[test]
fn trace_matches_brute_force() {
    let tris = random_tris(300, 7);
    let bvh = build(&tris, 3);
    assert_eq!(bvh.root & 7, BOX32);
    assert_eq!(word(&bvh.data, ROOT_AT), bvh.root);
    assert_eq!(node_at(bvh.root), HEADER_BYTES);
    assert_eq!(bvh.data.len() % 64, 0);
    assert!(bvh.data.len() <= console_nodes_bound(300, TRI_BYTES));
    let mut r = rng(99);
    let mut hits = 0;
    for _ in 0..2000 {
        let o = [r(-12.0, 12.0), r(-12.0, 12.0), r(-12.0, 12.0)];
        let to = [r(-6.0, 6.0), r(-6.0, 6.0), r(-6.0, 6.0)];
        let d = sub(to, o);
        let brute = tris
            .iter()
            .enumerate()
            .filter_map(|(i, t)| triangle_hit(t, o, d).map(|h| (h[0] / h[1], i as u32)))
            .filter(|&(t, _)| (0.0..100.0).contains(&t))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let got = bvh.trace(o, d, 100.0);
        assert_eq!(got.map(|g| g.1), brute.map(|b| b.1), "ray {o:?} → {to:?}");
        if let (Some(g), Some(b)) = (got, brute) {
            assert!((g.0 - b.0).abs() <= 1e-5 * b.0.max(1.0));
            hits += 1;
        }
    }
    assert!(hits > 300, "{hits} hits: the test rays should hit often");
}

#[test]
fn small_inputs() {
    assert_eq!(build(&[], 0).root, INVALID);
    // a lone triangle still sits under a box root
    let one = build(&random_tris(1, 1), 9);
    assert_eq!(one.data.len(), HEADER_BYTES + BOX_BYTES + TRI_BYTES);
    assert_eq!(word(&one.data, HEADER_BYTES), ((HEADER_BYTES + BOX_BYTES) / 8) as u32);
    let tri = HEADER_BYTES + BOX_BYTES;
    assert_eq!(word(&one.data, tri + 48), 9 << 8 | 1); // geometry, single, opaque
    assert_eq!(word(&one.data, tri + 52), 0); // primitive
    assert_eq!(word(&one.data, tri + 60) & 0xFF, 0x89); // no rotation, opaque
    let three = build(&random_tris(3, 2), 0);
    assert_eq!(word(&three.data, HEADER_BYTES + 12), INVALID); // 3 children, 4th unused
}

fn rotation(r: &mut impl FnMut(f32, f32) -> f32) -> [[f32; 3]; 3] {
    let q = [r(-1.0, 1.0), r(-1.0, 1.0), r(-1.0, 1.0), r(-1.0, 1.0)];
    let n = q.iter().map(|x| x * x).sum::<f32>().sqrt();
    let [w, x, y, z] = q.map(|v| v / n);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

#[test]
fn instance_node_layout() {
    let inst = Instance {
        transform: [[1.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, 6.0], [0.0, 0.0, 1.0, 7.0]],
        id: 0x123456,
        mask: 0xE5,
        contribution: 0xABCDEF,
        flags: 4,
        blas_address: 0x12_3456_7800,
        blas_root: 0x25,
        blas_bounds: ([-1.0; 3], [1.0; 3]),
    };
    let top = build_top(&[inst]);
    let at = HEADER_BYTES + BOX_BYTES;
    assert_eq!(word(&top.data, HEADER_BYTES), (at / 8) as u32 | INSTANCE);
    assert_eq!(word(&top.data, at + 48), 0xE512_3456);
    assert_eq!(word(&top.data, at + 52), 0x04AB_CDEF);
    assert_eq!(word(&top.data, at + 56), 0x8000_0025); // identity rotation: translation-only bit
    assert_eq!(word(&top.data, at + 60), 0x1234_5678);
    let w2o: Vec<f32> = (0..12).map(|k| f32::from_bits(word(&top.data, at + 64 + 4 * k))).collect();
    assert_eq!(w2o, [-5.0, -6.0, -7.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    // instance box = the bottom level's bounds moved to the instance
    assert_eq!(top.bounds(), ([4.0, 5.0, 6.0], [6.0, 7.0, 8.0]));
}

/// Two levels: 3 bottom levels, 24 instances (rotated + scaled + moved, some only moved),
/// traced as the game's shader does vs. every world-space triangle by brute force.
#[test]
fn scene_trace_matches_brute_force() {
    let mut r = rng(31);
    let blases: Vec<(Vec<Triangle>, Bvh)> = (0..3)
        .map(|k| {
            let t: Vec<Triangle> = random_tris(40 + 10 * k, 100 + k as u64).into_iter().map(|t| t.map(|v| v.map(|x| x * 0.25))).collect();
            let b = build(&t, 0);
            (t, b)
        })
        .collect();
    let addr = |k: usize| 0x10_0000u64 * (k as u64 + 1);
    let instances: Vec<Instance> = (0..24)
        .map(|i| {
            let k = i % 3;
            let s = [r(0.5, 2.0), r(0.5, 2.0), r(0.5, 2.0)];
            let rot = if i % 4 == 0 { [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] } else { rotation(&mut r) };
            let s = if i % 4 == 0 { [1.0; 3] } else { s };
            let t = [r(-20.0, 20.0), r(-20.0, 20.0), r(-20.0, 20.0)];
            let m = [0, 1, 2].map(|row| [rot[row][0] * s[0], rot[row][1] * s[1], rot[row][2] * s[2], t[row]]);
            Instance { transform: m, id: 1000 + i as u32, mask: 0xFF, contribution: 0, flags: 0, blas_address: addr(k), blas_root: blases[k].1.root, blas_bounds: blases[k].1.bounds() }
        })
        .collect();
    let top = build_top(&instances);
    assert!(top.data.len() <= console_nodes_bound(24, INSTANCE_BYTES));
    let lookup = |a: u64| (0..3).find(|&k| addr(k) == a).map(|k| blases[k].1.data.as_slice());
    let mut hits = 0;
    for _ in 0..3000 {
        let o = [r(-30.0, 30.0), r(-30.0, 30.0), r(-30.0, 30.0)];
        let to = [r(-20.0, 20.0), r(-20.0, 20.0), r(-20.0, 20.0)];
        let d = sub(to, o);
        let brute = instances
            .iter()
            .flat_map(|inst| {
                let k = (0..3).find(|&k| addr(k) == inst.blas_address).unwrap();
                blases[k].0.iter().enumerate().filter_map(move |(p, t)| {
                    let w = t.map(|v| apply(&inst.transform, v));
                    triangle_hit(&w, o, d).map(|h| (h[0] / h[1], p as u32, inst.id))
                })
            })
            .filter(|h| (0.0..100.0).contains(&h.0))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let got = top.trace_scene(&lookup, o, d, 100.0);
        assert_eq!(got.map(|g| (g.1, g.2)), brute.map(|b| (b.1, b.2)), "ray {o:?} → {to:?}");
        if let (Some(g), Some(b)) = (got, brute) {
            assert!((g.0 - b.0).abs() <= 1e-3 * b.0.max(1.0), "t {} vs {}", g.0, b.0);
            hits += 1;
        }
    }
    assert!(hits > 100, "{hits} hits");
}

#[test]
fn prebuild_size_and_compressed_header() {
    // matches XboxBvhBuilder.dll's GetRaytracingAccelerationStructurePrebuildInfo formula
    assert_eq!(prebuild_size(1, false), 1024);
    assert_eq!(prebuild_size(64, false), 13312);
    assert_eq!(prebuild_size(16, true), 5120);
    let compressed = 0x8102_0006u32.to_le_bytes();
    let rehydrated = 0x8002_0006u32.to_le_bytes();
    assert!(is_compressed_header(&compressed));
    assert!(!is_compressed_header(&rehydrated));
    assert!(!is_compressed_header(&[]));
}

/// The empty structure: a ray right through its (zero) bounds reaches no child, as a top or
/// a bottom level.
#[test]
fn the_empty_structure_has_nothing_to_hit() {
    let e = empty();
    assert_eq!(word(&e.data, ROOT_AT), e.root);
    let (o, d) = ([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    assert_eq!(intersect_node(&e.data, e.root, 100.0, o, d, d.map(|x| 1.0 / x), true), [INVALID; 4]);
    assert_eq!(e.trace(o, d, 100.0), None);
    assert_eq!(e.trace_scene(&|_| None, o, d, 100.0), None);
    let s = walk_scene(&mut space(&[(TOP_AT, e.data.clone())]), TOP_AT, &Limits::default(), &mut |_| true);
    assert_eq!((s.top.nodes, s.referenced.len(), s.cut), (1, 0, None));
}

/// An address space of `regions` (address, bytes): a read inside one of them only.
fn space(regions: &[(u64, Vec<u8>)]) -> impl FnMut(u64, &mut [u8]) -> bool + '_ {
    move |a, out| {
        let r = regions.iter().find(|(at, d)| a >= *at && a + out.len() as u64 <= at + d.len() as u64);
        r.map(|(at, d)| out.copy_from_slice(&d[(a - at) as usize..][..out.len()])).is_some()
    }
}

/// whole tiles over `[at, at + len)`
fn tiles_of(at: u64, len: u64) -> Vec<(u64, u64)> {
    let lo = at & !(WALK_TILE - 1);
    vec![(lo, (at + len).next_multiple_of(WALK_TILE) - lo)]
}

/// `n` instances spread over bottom levels at `blas`
fn top_over(blas: &[(u64, Bvh)], n: usize) -> Bvh {
    let mut r = rng(5);
    let instances: Vec<Instance> = (0..n)
        .map(|i| {
            let (addr, b) = &blas[i % blas.len()];
            let t = [r(-50.0, 50.0), r(-50.0, 50.0), r(-50.0, 50.0)];
            let m = [0, 1, 2].map(|row| [(row == 0) as u32 as f32, (row == 1) as u32 as f32, (row == 2) as u32 as f32, t[row]]);
            Instance { transform: m, id: i as u32, mask: 0xFF, contribution: 0, flags: 0, blas_address: *addr, blas_root: b.root, blas_bounds: b.bounds() }
        })
        .collect();
    build_top(&instances)
}

const TOP_AT: u64 = 0x20_0000_0000;

fn walk_all(regions: &[(u64, Vec<u8>)], lim: &Limits) -> Scene {
    walk_scene(&mut space(regions), TOP_AT, lim, &mut |_| true)
}

/// box + leaf nodes of a structure from the builder here (every node reachable)
fn node_count(b: &Bvh, leaf: usize, leaves: usize) -> u64 {
    (leaves + (b.data.len() - HEADER_BYTES - leaf * leaves) / BOX_BYTES) as u64
}

/// A top level of 600 instances (over 64 KiB) over 3 bottom levels, one of them neither at
/// nor a whole number of tiles: the walk reaches exactly each structure's bytes and tiles.
#[test]
fn walk_reaches_exactly_the_top_level_and_each_bottom_level() {
    let sizes = [30, 200, 1500];
    let addrs = [0x10_0000_0000u64, 0x10_0040_0000, 0x10_0081_2300];
    let blas: Vec<(u64, Bvh)> = (0..3).map(|k| (addrs[k], build(&random_tris(sizes[k], 40 + k as u64), 0))).collect();
    let top = top_over(&blas, 600);
    assert!(top.data.len() > 0x1_0000, "{} bytes", top.data.len());
    let mut regions: Vec<(u64, Vec<u8>)> = blas.iter().map(|(a, b)| (*a, b.data.clone())).collect();
    regions[0].1.resize(0x1_0000, 0); // a whole tile: read whole
    regions.push((TOP_AT, top.data.clone()));
    let s = walk_all(&regions, &Limits::default());
    assert_eq!(s.cut, None);
    let len = top.data.len() as u64;
    assert_eq!(s.top.span, (TOP_AT, TOP_AT + len));
    assert_eq!(s.top.nodes, node_count(&top, INSTANCE_BYTES, 600));
    assert_eq!(s.top.tiles, tiles_of(TOP_AT, len));
    assert_eq!(s.top.parents, None, "header @52 / @56 0: no parent array");
    assert_eq!(s.referenced, addrs);
    for (k, b) in s.bottoms.iter().enumerate() {
        let (a, built) = &blas[k];
        let len = built.data.len() as u64;
        assert_eq!((b.base, b.span, b.cut), (*a, (*a, *a + len), None), "bottom level {k}");
        assert_eq!(b.nodes, node_count(built, TRI_BYTES, sizes[k]), "bottom level {k}");
        assert_eq!(b.tiles, tiles_of(*a, len), "bottom level {k}");
    }
    // a bottom level known already is not walked again, still referenced
    let s2 = walk_scene(&mut space(&regions), TOP_AT, &Limits::default(), &mut |a| a != addrs[1]);
    assert_eq!((s2.referenced.len(), s2.bottoms.len()), (3, 2));
}

/// An instance's bottom level that cannot be read is left out and said so; the others are not.
#[test]
fn walk_leaves_out_an_unreadable_bottom_level() {
    let good = build(&random_tris(50, 3), 0);
    let blas = [(0x10_0000_0000u64, good), (0x30_0000_0000, build(&random_tris(5, 4), 0))];
    let top = top_over(&blas, 8);
    let regions = vec![(blas[0].0, blas[0].1.data.clone()), (TOP_AT, top.data.clone())];
    let s = walk_all(&regions, &Limits::default());
    assert_eq!(s.referenced, [0x10_0000_0000, 0x30_0000_0000]);
    assert_eq!(s.cut, Some("header unreadable"));
    assert_eq!((s.bottoms[0].nodes, s.bottoms[0].cut), (node_count(&blas[0].1, TRI_BYTES, 50), None));
    assert_eq!((s.bottoms[1].nodes, s.bottoms[1].tiles.len(), s.bottoms[1].cut), (0, 0, Some("header unreadable")));
    assert_eq!(s.top.nodes, node_count(&top, INSTANCE_BYTES, 8));
}

/// A box pointing back at the root (or twice at one child) is walked once.
#[test]
fn walk_visits_a_node_once_in_a_cycle() {
    let blas = [(0x10_0000_0000u64, build(&random_tris(5, 4), 0))];
    let mut top = top_over(&blas, 3);
    assert_eq!(word(&top.data, HEADER_BYTES + 12), INVALID);
    put(&mut top.data, HEADER_BYTES + 12, &[top.root]);
    let regions = vec![(blas[0].0, blas[0].1.data.clone()), (TOP_AT, top.data.clone())];
    let s = walk_all(&regions, &Limits::default());
    assert_eq!((s.top.nodes, s.top.cut), (4, None));
    let first = word(&top.data, HEADER_BYTES);
    put(&mut top.data, HEADER_BYTES + 12, &[first]);
    let regions = vec![(blas[0].0, blas[0].1.data.clone()), (TOP_AT, top.data.clone())];
    assert_eq!(walk_all(&regions, &Limits::default()).top.nodes, 4);
}

/// A root that is no node of a top level (a triangle, an unknown type, inside the header,
/// too far, not there) gives no node, and says why.
#[test]
fn walk_refuses_a_garbage_root() {
    let blas = [(0x10_0000_0000u64, build(&random_tris(5, 4), 0))];
    let top = top_over(&blas, 3);
    let cases = [(0x7u32 | (HEADER_BYTES as u32 / 8), "bad node id"), (HEADER_BYTES as u32 / 8, "bad node id"), (0x10 | BOX32, "bad node id"), (0x4000_0000 | BOX32, "bad node id"), (0x10_0000 | BOX32, "node unreadable")];
    for (root, why) in cases {
        let mut data = top.data.clone();
        put(&mut data, ROOT_AT, &[root]);
        let regions = vec![(blas[0].0, blas[0].1.data.clone()), (TOP_AT, data)];
        let s = walk_all(&regions, &Limits::default());
        assert_eq!((s.top.nodes, s.top.cut, s.referenced.len()), (0, Some(why), 0), "root {root:#x}");
        assert_eq!(s.top.tiles, tiles_of(TOP_AT, HEADER_BYTES as u64), "the header only");
    }
}

/// Memory that ends inside the structure: the nodes before it, and said so.
#[test]
fn walk_stops_at_truncated_memory() {
    let blas = [(0x10_0000_0000u64, build(&random_tris(5, 4), 0))];
    let top = top_over(&blas, 600);
    let half = top.data.len() / 2 + 0x40;
    let regions = vec![(blas[0].0, blas[0].1.data.clone()), (TOP_AT, top.data[..half].to_vec())];
    let s = walk_all(&regions, &Limits::default());
    assert_eq!(s.top.cut, Some("node unreadable"));
    assert!(s.top.nodes > 100 && s.top.nodes < node_count(&top, INSTANCE_BYTES, 600), "{} nodes", s.top.nodes);
    assert!(s.top.span.1 <= TOP_AT + half as u64);
    assert_eq!(s.referenced, [blas[0].0]);
}

/// The node, scene and byte caps end a walk with what it found.
#[test]
fn walk_stops_at_its_caps() {
    let blas = [(0x10_0000_0000u64, build(&random_tris(300, 4), 0))];
    let top = top_over(&blas, 600);
    let regions = vec![(blas[0].0, blas[0].1.data.clone()), (TOP_AT, top.data.clone())];
    let s = walk_all(&regions, &Limits { nodes: 10, ..Default::default() });
    assert_eq!((s.top.nodes, s.top.cut), (10, Some("node cap")));
    let all = node_count(&top, INSTANCE_BYTES, 600);
    let s = walk_all(&regions, &Limits { scene_nodes: all + 7, ..Default::default() });
    assert_eq!((s.top.nodes, s.bottoms[0].nodes, s.cut), (all, 7, Some("node cap")));
    let s = walk_all(&regions, &Limits { bytes: WALK_TILE, ..Default::default() });
    assert_eq!(s.top.cut, Some("byte cap"));
    assert!(s.top.span.1 <= TOP_AT + WALK_TILE);
    let s = walk_all(&regions, &Limits { bottoms: 0, ..Default::default() });
    assert_eq!((s.referenced.len(), s.cut), (0, Some("bottom-level cap")));
}

/// The parent pointer of every node reached, at header@52 / @56's place: before the nodes
/// here (in the tile before the structure's); one too far is left out, without overflow.
#[test]
fn walk_reaches_the_parent_pointers() {
    let blas = [(0x10_0000_0000u64, build(&random_tris(5, 4), 0))];
    let mut top = top_over(&blas, 600);
    let last = (top.data.len() - INSTANCE_BYTES) as u64 / 64;
    // shift = 0x40_0000 >> 6 − 0x40 >> 2 = 65520: the pointers from 4·(4 − 65520) on
    put(&mut top.data, 52, &[0x40_0000, 0x40]);
    let regions = vec![(blas[0].0, blas[0].1.data.clone()), (TOP_AT, top.data.clone())];
    let s = walk_all(&regions, &Limits::default());
    let p = |k: u64| TOP_AT - 4 * (65520 - k);
    assert_eq!(s.top.parents, Some((p(4), p(last) + 4)));
    assert_eq!(s.top.cut, None);
    let len = top.data.len() as u64;
    assert_eq!(s.top.tiles, [tiles_of(p(4), p(last) + 4 - p(4)), tiles_of(TOP_AT, len)].concat());
    // Out-of-range signed parent offset: shift = (0x8000_0000 >> 6) - ((0x8000_0000u32 as i32) >> 2)
    // = 570_425_344 -> d ≈ -2.125 GiB, exceeding WALK_SPAN (2 GiB) for every node.
    put(&mut top.data, 52, &[0x8000_0000, 0x8000_0000]);
    let regions = vec![(blas[0].0, blas[0].1.data.clone()), (TOP_AT, top.data.clone())];
    let s = walk_all(&regions, &Limits::default());
    assert_eq!((s.top.parents, s.top.cut), (None, Some("parent pointer out of range")));
    assert_eq!(s.top.tiles, tiles_of(TOP_AT, len));
}

#[test]
fn grazing_axis_aligned_ray_and_nan_box() {
    let mut data = vec![0u8; 256];
    let (c0, c1, c2, c3) = (0x10u32, 0x20u32, 0x30u32, 0x40u32);
    put(&mut data, 0, &[c0, c1, c2, c3]);
    let box_f = |mn: [f32; 3], mx: [f32; 3]| [mn[0], mn[1], mn[2], mx[0], mx[1], mx[2]].map(f32::to_bits);
    // child 0: normal box [-1..1, -1..1, 5..6]; ray origin lies right on x = -1.0 with dx = 0
    put(&mut data, 16, &box_f([-1.0, -1.0, 5.0], [1.0, 1.0, 6.0]));
    // child 1: NaN-disabled box (GPURT convention)
    put(&mut data, 40, &box_f([f32::NAN, -1.0, 2.0], [1.0, 1.0, 3.0]));
    // child 2: inverted empty box (mn.x > mx.x)
    put(&mut data, 64, &box_f([2.0, -1.0, 2.0], [-2.0, 1.0, 3.0]));
    // child 3: box missed along x (x in [0..1] while o.x = -1.0)
    put(&mut data, 88, &box_f([0.0, -1.0, 5.0], [1.0, 1.0, 6.0]));

    let o = [-1.0, 0.0, 0.0];
    let d = [0.0, 0.0, 1.0];
    let inv = [f32::INFINITY, f32::INFINITY, 1.0];
    let got = intersect_node(&data, BOX32, 100.0, o, d, inv, true);
    assert_eq!(got, [c0, INVALID, INVALID, INVALID]);
}

#[test]
fn triangle_hit_small_and_large_det_avoids_underflow_and_overflow() {
    let d = [0.0, 0.0, 1.0];
    // Tiny triangles where det * det underflows to subnormal (1e-40) or 0.0 (1e-48)
    for s in [1e-10f32, 1e-12f32] {
        let tri = [[0.0, 0.0, 0.0], [s, 0.0, 0.0], [0.0, s, 0.0]];
        assert!(triangle_hit(&tri, [2.0 * s, 2.0 * s, -1.0], d).is_none(), "s={s}: outside ray must miss");
        assert!(triangle_hit(&tri, [0.2 * s, 0.2 * s, -1.0], d).is_some(), "s={s}: inside ray must hit");
        // Opposite winding (det > 0)
        let rev = [[0.0, 0.0, 0.0], [0.0, s, 0.0], [s, 0.0, 0.0]];
        assert!(triangle_hit(&rev, [2.0 * s, 2.0 * s, -1.0], d).is_none(), "s={s} rev: outside ray must miss");
        assert!(triangle_hit(&rev, [0.2 * s, 0.2 * s, -1.0], d).is_some(), "s={s} rev: inside ray must hit");
    }
    // Huge triangle where det * det overflows to +inf
    let big = [[0.0, 0.0, 0.0], [1e10, 0.0, 0.0], [0.0, 1e10, 0.0]];
    assert!(triangle_hit(&big, [2e10, 2e10, -1.0], d).is_none());
    assert!(triangle_hit(&big, [2e9, 2e9, -1.0], d).is_some());
}

#[test]
fn triangle_node_types_0_to_3_select_expected_vertices() {
    // 5 vertices forming 4 triangles in distinct xy regions at distinct z planes:
    // v0=(0,0,1), v1=(2,0,1), v2=(1,2,1), v3=(3,2,2), v4=(1,4,3)
    let verts = [
        [0.0f32, 0.0, 1.0],
        [2.0, 0.0, 1.0],
        [1.0, 2.0, 1.0],
        [3.0, 2.0, 2.0],
        [1.0, 4.0, 3.0],
    ];
    let mut data = vec![0u8; 64];
    for (k, v) in verts.iter().enumerate() {
        for (c, &f) in v.iter().enumerate() {
            data[k * 12 + c * 4..k * 12 + c * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
    }
    // id dword at +60: I=1, J=2 (9) for all 4 triangle types
    data[60..64].copy_from_slice(&0x0909_0909u32.to_le_bytes());
    let d = [0.0, 0.0, 1.0];
    let inv = [f32::INFINITY, f32::INFINITY, 1.0];
    // Type 2 = (v2, v3, v4): centroid at ((1+3+1)/3, (2+2+4)/3) = (5/3, 8/3), z in 1..3
    let hit2 = intersect_node(&data, 2, 100.0, [5.0 / 3.0, 8.0 / 3.0, 0.0], d, inv, false).map(f32::from_bits);
    assert!(hit2[1] != 1.0 || hit2[0].is_finite(), "type 2 must hit (v2,v3,v4)");
    assert!(hit2[0].is_finite() && (hit2[0] / hit2[1] - 2.0).abs() < 1e-4);
    // Type 2 must miss a ray aimed at type 0's interior (1.0, 0.5)
    let miss2 = intersect_node(&data, 2, 100.0, [1.0, 0.5, 0.0], d, inv, false).map(f32::from_bits);
    assert!(miss2[0].is_infinite());
    // Type 3 = (v2, v4, v0): centroid at ((1+1+0)/3, (2+4+0)/3) = (2/3, 2.0)
    let hit3 = intersect_node(&data, 3, 100.0, [2.0 / 3.0, 2.0, 0.0], d, inv, false).map(f32::from_bits);
    assert!(hit3[0].is_finite() && (hit3[0] / hit3[1] - 5.0 / 3.0).abs() < 1e-4);
    // Type 3 must miss a ray aimed at type 0's interior (1.0, 0.5)
    let miss3 = intersect_node(&data, 3, 100.0, [1.0, 0.5, 0.0], d, inv, false).map(f32::from_bits);
    assert!(miss3[0].is_infinite());
}

#[test]
fn empty_bvh_bounds_does_not_panic() {
    let empty = build(&[], 0);
    assert_eq!(empty.bounds(), ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]));
    let empty_top = build_top(&[]);
    assert_eq!(empty_top.bounds(), ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]));
}

#[test]
fn nan_ray_misses_all_boxes() {
    let mut data = vec![0u8; 256];
    put(&mut data, 0, &[0x10, INVALID, INVALID, INVALID]);
    let box_f = [0.0f32, 0.0, 0.0, 1.0, 1.0, 1.0].map(f32::to_bits);
    put(&mut data, 16, &box_f);
    let got = intersect_node(&data, BOX32, 100.0, [f32::NAN; 3], [f32::NAN; 3], [f32::NAN; 3], true);
    assert_eq!(got, [INVALID; 4], "a NaN ray must miss all child AABBs");
    let got_o = intersect_node(&data, BOX32, 100.0, [f32::NAN, 0.5, 0.5], [1.0, 0.0, 0.0], [1.0, f32::INFINITY, f32::INFINITY], true);
    assert_eq!(got_o, [INVALID; 4], "a ray with NaN origin must miss");
}

#[test]
fn all_zero_box_node_returns_miss_instead_of_child_zero() {
    let zeros = vec![0u8; 256];
    let o = [-1.0, 0.0, 0.0];
    let d = [1.0, 0.0, 0.0];
    let inv = [1.0, f32::INFINITY, f32::INFINITY];
    assert_eq!(intersect_node(&zeros, BOX32, 100.0, o, d, inv, true), [INVALID; 4], "all-zero box32 must miss");
    assert_eq!(intersect_node(&zeros, 4, 100.0, o, d, inv, true), [INVALID; 4], "all-zero box16 must miss");
}

#[test]
fn walk_records_unreadable_tiles_separately_from_reachable_tiles() {
    let blas_at: u64 = 0x10_0000_0000;
    let mut blas0 = vec![0u8; WALK_TILE as usize];
    let root = (HEADER_BYTES / 8) as u32 | BOX32;
    let child_in_tile1 = (WALK_TILE / 8) as u32;
    put(&mut blas0, ROOT_AT, &[root]);
    put(&mut blas0, HEADER_BYTES, &[child_in_tile1, INVALID, INVALID, INVALID]);
    let inst = Instance {
        transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        id: 0,
        mask: 0xFF,
        contribution: 0,
        flags: 0,
        blas_address: blas_at,
        blas_root: root,
        blas_bounds: ([-1.0; 3], [1.0; 3]),
    };
    let top = build_top(&[inst]);
    let regions = vec![(TOP_AT, top.data.clone()), (blas_at, blas0)];
    let s = walk_all(&regions, &Limits::default());
    assert_eq!(s.cut, Some("node unreadable"));
    assert_eq!(s.bottoms.len(), 1);
    assert_eq!(s.bottoms[0].nodes, 1);
    assert_eq!(s.bottoms[0].tiles, vec![(blas_at, WALK_TILE)]);
    assert_eq!(s.bottoms[0].unreadable_tiles, vec![(blas_at + WALK_TILE, WALK_TILE)]);
    let ci = s.cut_info.expect("cut_info populated");
    assert_eq!(ci.level_va, blas_at);
    assert_eq!(ci.node, child_in_tile1);
    assert_eq!(ci.missing_tile, blas_at + WALK_TILE);
    assert_eq!(ci.reason, "node unreadable");
}

/// Helper: build a valid dehydrated `0x81020006` compressed BLAS header with exact byte size
/// `(nodes_64b + 1) * 64`. `h52` (`off_leaves`) is absolute (`>= 64`), and `w40` (`off_hier`)
/// is 128-byte aligned past the leaf array (`(h52 + num_leaves * 64).next_multiple_of(128)`).
fn make_compressed_blas(total_bytes: usize, h52: u32, num_leaves: u32, root: u32) -> Vec<u8> {
    assert!(total_bytes >= 128 && total_bytes % 64 == 0);
    let mut data = vec![0u8; total_bytes];
    let nodes_64b = (total_bytes / 64 - 1) as u32;
    let off_hier = (h52 + num_leaves * 64).next_multiple_of(128);
    let h56 = (64i32 - (num_leaves as i32) * 4) as u32;
    put(&mut data, 0, &[0x8102_0006, nodes_64b]);
    put(&mut data, 12, &[num_leaves]);
    put(&mut data, 40, &[off_hier]);
    put(&mut data, ROOT_AT, &[root]);
    put(&mut data, 52, &[h52, h56]);
    data
}

#[test]
fn compressed_blas_valid_header_and_o_n_tiles_walk() {
    const BLAS_AT: u64 = 0x14_0010_0100;
    // 256 KiB compressed BLAS spanning 5 tiles (unaligned +0x100 start).
    const TOTAL: usize = 256 * 1024;
    let h52 = 0x200u32;
    let num_leaves = 100u32;
    let root_off = TOTAL - 128;
    let root = ((root_off / 8) as u32) | BOX32;
    let mut blas = make_compressed_blas(TOTAL, h52, num_leaves, root);
    // Fill interior with dehydrated chunk descriptors (0x0400_0000 / 0x0200_0000) that would
    // look like +512 MiB child offsets if a node walk were mistakenly attempted.
    for off in (h52 as usize..TOTAL).step_by(64) {
        put(&mut blas, off, &[0x0400_0000, 0x0200_0000, 0x0400_0000, 0x0200_0000]);
    }
    assert_eq!(compressed_blas_bytes(&blas), Some(TOTAL as u64));

    let inst = Instance {
        transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        id: 0,
        mask: 0xFF,
        contribution: 0,
        flags: 0,
        blas_address: BLAS_AT,
        blas_root: root,
        blas_bounds: ([-1.0; 3], [1.0; 3]),
    };
    let top = build_top(&[inst]);
    let regions = vec![(TOP_AT, top.data.clone()), (BLAS_AT, blas.clone())];
    let s = walk_all(&regions, &Limits::default());
    assert_eq!(s.cut, None);
    assert_eq!(s.bottoms.len(), 1);
    let b = &s.bottoms[0];
    assert_eq!(b.nodes, (TOTAL / 64 - 1) as u64);
    assert_eq!(b.span, (BLAS_AT, BLAS_AT + TOTAL as u64));
    assert_eq!(b.parents, Some((BLAS_AT + 64, BLAS_AT + h52 as u64)));
    assert_eq!(b.tiles, tiles_of(BLAS_AT, TOTAL as u64));
    assert!(b.unreadable_tiles.is_empty());

    // Partial truncation: only first 2 tiles readable -> remaining 3 tiles recorded in unreadable_tiles.
    let partial_len = (2 * WALK_TILE - 0x100) as usize;
    let regions_part = vec![(TOP_AT, top.data.clone()), (BLAS_AT, blas[..partial_len].to_vec())];
    let sp = walk_all(&regions_part, &Limits::default());
    assert_eq!(sp.cut, Some("node unreadable"));
    let bp = &sp.bottoms[0];
    assert_eq!(bp.tiles, vec![(BLAS_AT & !(WALK_TILE - 1), 2 * WALK_TILE)]);
    assert_eq!(
        bp.unreadable_tiles,
        vec![((BLAS_AT & !(WALK_TILE - 1)) + 2 * WALK_TILE, 3 * WALK_TILE)]
    );

    // Byte cap terminates tile probing cleanly with "byte cap".
    let s_cap = walk_all(&regions, &Limits { bytes: 2 * WALK_TILE, ..Default::default() });
    assert_eq!(s_cap.cut, Some("byte cap"));
    assert_eq!(s_cap.bottoms[0].cut, Some("byte cap"));
}

#[test]
fn compressed_blas_corrupted_header_falls_back_to_normal_walk() {
    let valid = make_compressed_blas(4096, 0x100, 16, ((4096 - 128) / 8) as u32 | BOX32);
    assert_eq!(compressed_blas_bytes(&valid), Some(4096));

    // Short slice (< 64 B) rejected.
    assert_eq!(compressed_blas_bytes(&valid[..63]), None);
    // Non-BLAS (bit 31 clear) or uncompressed (bit 24 clear) or wrong version rejected.
    for bad_w0 in [0x0102_0006u32, 0x8002_0006, 0x8102_0005] {
        let mut d = valid.clone();
        put(&mut d, 0, &[bad_w0]);
        assert_eq!(compressed_blas_bytes(&d), None, "w0={bad_w0:#x}");
    }
    // total_bytes < 128 (word 4 == 0) rejected.
    {
        let mut d = valid.clone();
        put(&mut d, 4, &[0]);
        assert_eq!(compressed_blas_bytes(&d), None);
    }
    // Both odd and even leaf counts align off_hier up to 128 B.
    {
        let odd_leaves = make_compressed_blas(4096, 0x100, 15, ((4096 - 128) / 8) as u32 | BOX32);
        assert_eq!(compressed_blas_bytes_checked(&odd_leaves), Ok(4096));
    }
    // Absolute w52 < 64 or > total_bytes rejected with off_leaves_oob.
    {
        let mut d = valid.clone();
        put(&mut d, 52, &[32]);
        assert_eq!(compressed_blas_bytes_checked(&d), Err("off_leaves_oob"));
    }
    {
        let mut d = valid.clone();
        put(&mut d, 52, &[4096 + 64]);
        assert_eq!(compressed_blas_bytes_checked(&d), Err("off_leaves_oob"));
    }
    // (a) Non-64B-aligned w52 is rejected explicitly (never silently rounded up by align_up(128)),
    // while 64B-aligned non-128B-aligned w52 (e.g. 0xc0) is handled explicitly via the 128B
    // hierarchy alignment rule.
    {
        let mut d = valid.clone();
        put(&mut d, 12, &[1]);
        put(&mut d, 52, &[0x60]); // 32B-aligned, not 64B-aligned; (0x60 + 64).next_multiple_of(128) would be 0x100
        put(&mut d, 40, &[0x100]);
        assert_eq!(compressed_blas_bytes_checked(&d), Err("off_leaves_unaligned"));
    }
    {
        // w52 = 0xc0 (64B-aligned, non-128B-aligned): 1 leaf ends at 0x100 (already 128B-aligned);
        // 2 leaves end at 0x140 -> requires 128B-aligned w40 = 0x180 (0x140 rejected).
        let ok_c0_1 = make_compressed_blas(4096, 0xc0, 1, ((4096 - 128) / 8) as u32 | BOX32);
        assert_eq!(compressed_blas_bytes_checked(&ok_c0_1), Ok(4096));
        let ok_c0_2 = make_compressed_blas(4096, 0xc0, 2, ((4096 - 128) / 8) as u32 | BOX32);
        assert_eq!(compressed_blas_bytes_checked(&ok_c0_2), Ok(4096));
        let mut bad_c0_2 = ok_c0_2;
        put(&mut bad_c0_2, 40, &[0x140]);
        assert_eq!(compressed_blas_bytes_checked(&bad_c0_2), Err("off_hier_mismatch"));
    }
    // (b) Overflow near u32::MAX (and u32-wrapping leaf_bytes) is rejected cleanly via u64 checked
    // arithmetic / checked_next_multiple_of without panic or wraparound spoofing.
    {
        let mut d = valid.clone();
        put(&mut d, 12, &[u32::MAX]);
        assert_eq!(compressed_blas_bytes_checked(&d), Err("off_hier_mismatch"));
    }
    {
        // In 32-bit wrapping math: 0x80 + 0x03ff_ffff * 64 wraps to 0x40 -> align_up(128) == 0x80.
        let mut d = valid.clone();
        put(&mut d, 52, &[0x80]);
        put(&mut d, 12, &[0x03ff_ffff]);
        put(&mut d, 40, &[0x80]);
        assert_eq!(compressed_blas_bytes_checked(&d), Err("off_hier_mismatch"));
    }
    {
        let mut d = valid.clone();
        put(&mut d, 52, &[u32::MAX]);
        assert_eq!(compressed_blas_bytes_checked(&d), Err("off_leaves_oob"));
    }
    {
        let mut d = valid.clone();
        put(&mut d, 4, &[u32::MAX]);
        assert_eq!(compressed_blas_bytes_checked(&d), Err("total_bytes_oob"));
    }
    // (c) Hierarchy starting exactly at total_bytes - 64 (0x440 - 0x40 = 0x400, 128B-aligned).
    {
        let root_at_tail = ((0x400 / 8) as u32) | BOX32;
        let tail_hier = make_compressed_blas(0x440, 0x80, 14, root_at_tail);
        assert_eq!(word(&tail_hier, 40), 0x400);
        assert_eq!(compressed_blas_bytes_checked(&tail_hier), Ok(0x440));
    }
    // off_hier mismatch (e.g. off by +64 on an even leaf count, or unaligned) rejected.
    {
        let mut d = valid.clone();
        put(&mut d, 40, &[0x100 + 17 * 64]);
        assert_eq!(compressed_blas_bytes_checked(&d), Err("off_hier_mismatch"));
    }
    // root offset out of [64, total_bytes - 64] rejected.
    {
        let mut d = valid.clone();
        put(&mut d, ROOT_AT, &[((4096 / 8) as u32) | BOX32]);
        assert_eq!(compressed_blas_bytes(&d), None);
    }
    // Corrupted compressed header in a real walk falls back to standard traversal (and hits bad node id).
    const BLAS_AT: u64 = 0x14_0020_0000;
    let mut bad = valid;
    put(&mut bad, 40, &[0xDEAD_BEEF]); // breaks off_hier invariant
    put(&mut bad, ROOT_AT, &[0x10 | BOX32]); // root inside header (< 256)
    let inst = Instance {
        transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        id: 0,
        mask: 0xFF,
        contribution: 0,
        flags: 0,
        blas_address: BLAS_AT,
        blas_root: 0x10 | BOX32,
        blas_bounds: ([-1.0; 3], [1.0; 3]),
    };
    let top = build_top(&[inst]);
    let s = walk_all(&[(TOP_AT, top.data), (BLAS_AT, bad)], &Limits::default());
    assert_eq!(s.bottoms.len(), 1);
    assert_eq!(s.bottoms[0].nodes, 0);
    assert_eq!(s.bottoms[0].cut, Some("compressed header rejected"));
    let rej = s.compressed_reject.expect("compressed_reject populated on invalid compressed header");
    assert_eq!(rej.level_va, BLAS_AT);
    assert_eq!(rej.reject_reason, "off_hier_oob");
    assert_eq!(rej.w40, 0xDEAD_BEEF);
}

#[test]
fn compressed_blas_compact_128_bytes_does_not_read_past_128b() {
    // 256-byte aligned (as encoded in TLAS instance word @60 = addr >> 8); only 128 B mapped.
    const BLAS_AT: u64 = 0x14_0030_FF00;
    let root = (64 / 8) as u32; // triangle leaf at offset 64
    let blas = make_compressed_blas(128, 64, 1, root);
    assert_eq!(compressed_blas_bytes(&blas), Some(128));

    let inst = Instance {
        transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        id: 0,
        mask: 0xFF,
        contribution: 0,
        flags: 0,
        blas_address: BLAS_AT,
        blas_root: root,
        blas_bounds: ([-1.0; 3], [1.0; 3]),
    };
    let top = build_top(&[inst]);
    let s = walk_all(&[(TOP_AT, top.data), (BLAS_AT, blas)], &Limits::default());
    assert_eq!(s.cut, None, "128 B compressed BLAS must not read bytes 128..256");
    assert_eq!(s.bottoms.len(), 1);
    let b = &s.bottoms[0];
    assert_eq!(b.nodes, 1);
    assert_eq!(b.span, (BLAS_AT, BLAS_AT + 128));
    assert_eq!(b.parents, None, "h52 == 64 has no parent table");
    assert_eq!(b.tiles, vec![(BLAS_AT & !(WALK_TILE - 1), WALK_TILE)]);
    assert!(b.unreadable_tiles.is_empty());
}

#[test]
fn static_negative_h56_leaf_nodes_do_not_overtouch_preceding_tile() {
    const BLAS_TILE: u64 = 0x14_0040_0000;
    const BLAS_AT: u64 = BLAS_TILE + 0x100; // 256 B into tile (negative offset would hit PREV_TILE)
    const H52: usize = 0x200; // leaves start at +0x200; parents occupy [0x40 .. 0x200)
    // Static BLAS formula: h56 = 0x40 - num_leaves * 4 = 64 - 800 = -736 (0xFFFF_FD20).
    // Box at OFF_HIER (+0x3400) has d = 4 * (0x3400/64 - (0x200/64 - (-736)/4)) = +64.
    // Leaf at H52 (+0x200) has d = -736 (< -256 -> would falsely land in PREV_TILE if touched).
    const MANY_LEAVES: usize = 200;
    const OFF_HIER_MANY: usize = H52 + MANY_LEAVES * 64; // +0x3400
    let h56 = (64i32 - (MANY_LEAVES as i32) * 4) as u32; // -736 = 0xFFFF_FD20

    let mut blas = vec![0u8; OFF_HIER_MANY + BOX_BYTES];
    let root = ((OFF_HIER_MANY / 8) as u32) | BOX32;
    let leaf0 = (H52 / 8) as u32; // triangle leaf at +0x200 -> d = -736 (inside PREV_TILE!)
    put(&mut blas, 0, &[0x8002_0006]); // rehydrated (uncompressed) static BLAS
    put(&mut blas, 12, &[MANY_LEAVES as u32]);
    put(&mut blas, 40, &[OFF_HIER_MANY as u32]);
    put(&mut blas, ROOT_AT, &[root]);
    put(&mut blas, 52, &[H52 as u32, h56]);
    put(&mut blas, OFF_HIER_MANY, &[leaf0, INVALID, INVALID, INVALID]);
    put(&mut blas, H52 + 48, &[1, 0, INVALID, 0x89]);

    let inst = Instance {
        transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        id: 0,
        mask: 0xFF,
        contribution: 0,
        flags: 0,
        blas_address: BLAS_AT,
        blas_root: root,
        blas_bounds: ([-1.0; 3], [1.0; 3]),
    };
    let top = build_top(&[inst]);
    let s = walk_all(&[(TOP_AT, top.data), (BLAS_AT, blas)], &Limits::default());
    assert_eq!(s.cut, None);
    assert_eq!(s.bottoms.len(), 1);
    let b = &s.bottoms[0];
    assert_eq!(b.nodes, 2);
    // Only the box node's parent at `BLAS_AT + 0x40` is touched; leaf0's `d = -736` is skipped.
    assert_eq!(b.parents, Some((BLAS_AT + 0x40, BLAS_AT + 0x44)));
    assert_eq!(
        b.tiles,
        vec![(BLAS_TILE, WALK_TILE)],
        "static negative-h56 leaf must never falsely touch the preceding 64 KiB tile"
    );
}

#[test]
fn small_uncompressed_v6_blas_with_h52_below_256_walks_leaves_and_rejects_parent_table_nodes() {
    const BLAS_AT: u64 = 0x14_0050_0100;
    // Real hardware uncompressed small v6 BLAS (`0x80000006`) with 64 B header, 128 B parent table
    // `[0x40..0xc0)`, leaves starting at `h52 = 0xc0` (`node 0x18`, `0x20`), and root box32 at
    // `0x200` (`node 0x44`, children `[0x18, INVALID, 0x20, INVALID]`).
    let h52 = 0xc0u32;
    let h56 = 0x40u32;
    let root = ((0x200 / 8) as u32) | BOX32; // 0x44
    let leaf0 = (0xc0 / 8) as u32; // 0x18 (below HEADER_BYTES = 256!)
    let leaf1 = (0x100 / 8) as u32; // 0x20
    let mut blas = vec![0u8; 0x200 + BOX_BYTES];
    put(&mut blas, 0, &[0x8000_0006]);
    put(&mut blas, 12, &[2]);
    put(&mut blas, 40, &[0x200]);
    put(&mut blas, ROOT_AT, &[root]);
    put(&mut blas, 52, &[h52, h56]);
    put(&mut blas, 0x200, &[leaf0, INVALID, leaf1, INVALID]);

    let inst = Instance {
        transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        id: 0,
        mask: 0xFF,
        contribution: 0,
        flags: 0,
        blas_address: BLAS_AT,
        blas_root: root,
        blas_bounds: ([-1.0; 3], [1.0; 3]),
    };
    let top = build_top(&[inst]);
    let s = walk_all(&[(TOP_AT, top.data.clone()), (BLAS_AT, blas.clone())], &Limits::default());
    assert_eq!(s.cut, None, "leaf0 at +0xc0 must not be cut as bad node id");
    assert_eq!(s.bottoms.len(), 1);
    let b = &s.bottoms[0];
    assert_eq!(b.nodes, 3);
    assert_eq!(b.cut, None);
    // leaf0 (+0xc0) parent is at +0x40; root (+0x200) parent is at +0x54..+0x58.
    assert_eq!(b.parents, Some((BLAS_AT + 0x40, BLAS_AT + 0x58)));
    assert_eq!(b.span, (BLAS_AT, BLAS_AT + 0x200 + BOX_BYTES as u64));

    // A bogus child pointing inside the parent table `[0x40..0xc0)` (`node 0x08` -> +0x40 < h52)
    // must still be rejected as `bad node id`.
    put(&mut blas, 0x200, &[0x08, INVALID, leaf1, INVALID]);
    let s_bad = walk_all(&[(TOP_AT, top.data.clone()), (BLAS_AT, blas.clone())], &Limits::default());
    assert_eq!(s_bad.bottoms[0].cut, Some("bad node id"));

    // Second observed small v6 size: `h52 = 0x80` (64 B parent table `[0x40..0x80)`, leaf0 at
    // `+0x80` -> `node 0x10`). Leaf at `+0x80` walks cleanly; node inside `[0x40..0x80)` is cut.
    {
        let leaf_80 = (0x80 / 8) as u32; // 0x10
        let mut blas80 = vec![0u8; 0x200 + BOX_BYTES];
        put(&mut blas80, 0, &[0x8000_0006]);
        put(&mut blas80, 12, &[2]);
        put(&mut blas80, 40, &[0x200]);
        put(&mut blas80, ROOT_AT, &[root]);
        put(&mut blas80, 52, &[0x80, 0x40]);
        put(&mut blas80, 0x200, &[leaf_80, INVALID, leaf1, INVALID]);
        let s80 = walk_all(&[(TOP_AT, top.data.clone()), (BLAS_AT, blas80.clone())], &Limits::default());
        assert_eq!(s80.cut, None, "leaf at +0x80 must not be cut as bad node id");
        assert_eq!(s80.bottoms[0].nodes, 3);
        assert_eq!(s80.bottoms[0].cut, None);
        put(&mut blas80, 0x200, &[0x08, INVALID, leaf1, INVALID]);
        let s80_bad = walk_all(&[(TOP_AT, top.data.clone()), (BLAS_AT, blas80)], &Limits::default());
        assert_eq!(s80_bad.bottoms[0].cut, Some("bad node id"));
    }

    // Non-64B-aligned `h52` (e.g. `0xa0`) must NOT take the compact path and stays on the 256 B
    // header bound (`leaf0 = 0x18` at `+0xc0 < 256` is cut as `bad node id`).
    {
        let mut unaligned = vec![0u8; 0x200 + BOX_BYTES];
        put(&mut unaligned, 0, &[0x8000_0006]);
        put(&mut unaligned, 12, &[2]);
        put(&mut unaligned, 40, &[0x200]);
        put(&mut unaligned, ROOT_AT, &[root]);
        put(&mut unaligned, 52, &[0xa0, 0x40]);
        put(&mut unaligned, 0x200, &[leaf0, INVALID, leaf1, INVALID]);
        let su = walk_all(&[(TOP_AT, top.data), (BLAS_AT, unaligned)], &Limits::default());
        assert_eq!(su.bottoms[0].cut, Some("bad node id"));
    }
}

use super::*;

/// Ray tracing: image_bvh(64)_intersect_ray on a hand-built BVH (box32 root with 4 children,
/// a box16 node, triangles), several rays; sorted and unsorted box results, triangle hit as
/// (t, denominator, i, j) numerators, misses, and the 64-bit node pointer form.
#[test]
fn gpu_bvh_intersect_ray() {
    if !gpu_ready() {
        return;
    }
    let base = 0x1000usize;
    let mut mem = vec![0u32; 0x2000 / 4];
    let w = |mem: &mut Vec<u32>, at: usize, vals: &[u32]| mem[(base + at) / 4..(base + at) / 4 + vals.len()].copy_from_slice(vals);
    let ff = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let (root, box16, tri_a, tri_b) = (5u32, (0x80u32 >> 3) | 4, 0xC0u32 >> 3, 0x100u32 >> 3);
    // root box32 at 0: children + boxes (min xyz, max xyz)
    w(&mut mem, 0, &[tri_a, box16, 0xFFFF_FFFF, tri_b]);
    w(&mut mem, 16, &ff(&[-1.0, -1.0, 5.0, 1.0, 1.0, 6.0])); // triangle A's box: entry t = 5
    w(&mut mem, 40, &ff(&[-1.0, -1.0, 2.0, 1.0, 1.0, 3.0])); // box16 node's box: t = 2
    w(&mut mem, 64, &ff(&[-1.0, -1.0, 0.5, 1.0, 1.0, 0.7])); // invalid child: never reported
    w(&mut mem, 88, &ff(&[10.0, -1.0, 8.0, 11.0, 1.0, 9.0])); // off the ray
    // box16 node at 0x80: one child (triangle B) in z 6..7, half floats
    let h = |x: f32| half_bits(x);
    w(&mut mem, 0x80, &[tri_b, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF]);
    w(&mut mem, 0x90, &[h(-1.0) | h(-1.0) << 16, h(6.0) | h(1.0) << 16, h(1.0) | h(7.0) << 16]);
    // triangles: A in z = 5 (hit at u = v = 0.5 from the origin), B in z = 6.5
    w(&mut mem, 0xC0, &ff(&[-1.0, -1.0, 5.0, 1.0, -1.0, 5.0, -1.0, 1.0, 5.0]));
    w(&mut mem, 0x100, &ff(&[-1.0, -1.0, 6.5, 1.0, -1.0, 6.5, -1.0, 1.0, 6.5]));
    // triangle id 9: I = vertex 1, J = vertex 2 (no rotation)
    w(&mut mem, 0xC0 + 60, &[9]);
    w(&mut mem, 0x100 + 60, &[9]);
    let mimg = |n: &'static str, vdata: u64, vaddr: u64, srsrc: u64| encode(n, "ENC_MIMG", &[("VDATA", vdata), ("VADDR", vaddr), ("SRSRC", srsrc), ("DMASK", 15)], None).unwrap();
    let mut code = Vec::new();
    code.extend(mimg("IMAGE_BVH_INTERSECT_RAY", 100, 0, 2)); // root, sorting
    code.extend(mimg("IMAGE_BVH_INTERSECT_RAY", 104, 0, 3)); // root, no sorting
    code.extend(mimg("IMAGE_BVH_INTERSECT_RAY", 108, 20, 2)); // box16 node
    code.extend(mimg("IMAGE_BVH_INTERSECT_RAY", 112, 40, 2)); // triangle A
    code.extend(mimg("IMAGE_BVH64_INTERSECT_RAY", 116, 60, 2)); // triangle A, 64-bit node id
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    st.sgpr[8..12].copy_from_slice(&[(base >> 8) as u32, 1 << 31, u32::MAX, 1 << 24]);
    st.sgpr[12..16].copy_from_slice(&[(base >> 8) as u32, 0, u32::MAX, 1 << 24]);
    // lane 0: ray along +z from the origin; lane 1: the same with t max 3.5; lane 2: from (5, 5)
    let ray = |l: usize| -> ([f32; 3], f32) {
        match l % 3 {
            0 => ([0.0, 0.0, 0.0], 100.0),
            1 => ([0.0, 0.0, 0.0], 3.5),
            _ => ([5.0, 5.0, 0.0], 100.0),
        }
    };
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let (o, tmax) = ray(l);
        let rest = |r: &mut Vec<u32>, at: usize| {
            let v = [tmax, o[0], o[1], o[2], 0.0, 0.0, 1.0, f32::INFINITY, f32::INFINITY, 1.0];
            for (k, x) in v.iter().enumerate() {
                r[at + k] = x.to_bits();
            }
        };
        r[0] = root;
        rest(r, 1);
        r[20] = box16;
        rest(r, 21);
        r[40] = tri_a;
        rest(r, 41);
        r[60] = tri_a;
        r[61] = 0;
        rest(r, 62);
    }
    let res = runner::run_code(&code, &st, &mem).unwrap();
    const F: u32 = 0xFFFF_FFFF;
    for l in 0..64usize {
        let v = &res.vgpr[l];
        let q = |at: usize| [v[at], v[at + 1], v[at + 2], v[at + 3]];
        match l % 3 {
            0 => {
                assert_eq!(q(100), [box16, tri_a, F, F], "lane {l}: box32, closest first");
                assert_eq!(q(104), [tri_a, box16, F, F], "lane {l}: box32 without sorting keeps child order");
                assert_eq!(q(108), [tri_b, F, F, F], "lane {l}: box16");
            }
            1 => {
                assert_eq!(q(100), [box16, F, F, F], "lane {l}: t max 3.5 excludes the box at t = 5");
                assert_eq!(q(108), [F, F, F, F], "lane {l}: box16 at t = 6 beyond t max");
            }
            _ => {
                assert_eq!(q(100), [F, F, F, F], "lane {l}: ray from (5, 5) misses every box");
                assert_eq!(q(112)[0], f32::INFINITY.to_bits(), "lane {l}: triangle missed → t = inf");
            }
        }
        if l % 3 != 2 {
            let tri = q(112).map(f32::from_bits);
            let (t, i, j) = (tri[0] / tri[1], tri[2] / tri[1], tri[3] / tri[1]);
            assert_eq!((t, i, j), (5.0, 0.5, 0.5), "lane {l}: triangle hit (t, i, j)");
            assert_eq!(q(116), q(112), "lane {l}: 64-bit node pointer gives the same");
        }
    }
}

/// A BVH from the builder (gpu::bvh) through the translated image_bvh_intersect_ray: every
/// lane tests one built node (box32 or triangle) with its own ray; the GPU must agree with
/// the CPU node test the builder's traversal uses.
#[test]
fn gpu_built_bvh_nodes_match_the_cpu_node_test() {
    use crate::gpu::bvh;
    if !gpu_ready() {
        return;
    }
    let tris = bvh::tests::random_tris(40, 5);
    let b = bvh::build(&tris, 0);
    // every node id, root first
    let mut nodes = vec![];
    let mut todo = vec![b.root];
    while let Some(n) = todo.pop() {
        nodes.push(n);
        if n & 7 == bvh::BOX32 {
            let at = ((n & !7) as usize) << 3;
            for k in 0..4 {
                let c = u32::from_le_bytes(b.data[at + 4 * k..at + 4 * k + 4].try_into().unwrap());
                if c != bvh::INVALID {
                    todo.push(c);
                }
            }
        }
    }
    let base = 0x1000usize;
    let mut mem = vec![0u32; (base + b.data.len()) / 4 + 64];
    for (k, c) in b.data.chunks(4).enumerate() {
        mem[base / 4 + k] = u32::from_le_bytes(c.try_into().unwrap());
    }
    let mut code = encode("IMAGE_BVH_INTERSECT_RAY", "ENC_MIMG", &[("VDATA", 100), ("VADDR", 0), ("SRSRC", 2), ("DMASK", 15)], None).unwrap();
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    st.sgpr[8..12].copy_from_slice(&[(base >> 8) as u32, 1 << 31, u32::MAX, 1 << 24]);
    let mut r = bvh::tests::rng(17);
    let mut rays = vec![];
    for (l, v) in st.vgpr.iter_mut().enumerate() {
        let node = nodes[l % nodes.len()];
        let o = [r(-12.0, 12.0), r(-12.0, 12.0), r(-12.0, 12.0)];
        let to = [r(-6.0, 6.0), r(-6.0, 6.0), r(-6.0, 6.0)];
        let d = [to[0] - o[0], to[1] - o[1], to[2] - o[2]];
        let inv = d.map(|x| 1.0 / x);
        v[0] = node;
        for (k, x) in [100.0f32, o[0], o[1], o[2], d[0], d[1], d[2], inv[0], inv[1], inv[2]].iter().enumerate() {
            v[1 + k] = x.to_bits();
        }
        rays.push((node, o, d, inv));
    }
    let res = runner::run_code(&code, &st, &mem).unwrap();
    let (mut boxes, mut tri_hits) = (0, 0);
    for (l, &(node, o, d, inv)) in rays.iter().enumerate() {
        let gpu: [u32; 4] = res.vgpr[l][100..104].try_into().unwrap();
        let cpu = bvh::intersect_node(&b.data, node, 100.0, o, d, inv, true);
        if node & 7 == bvh::BOX32 {
            assert_eq!(gpu, cpu, "lane {l}: box node {node:#x}");
            boxes += 1;
        } else {
            let (g, c) = (gpu.map(f32::from_bits), cpu.map(f32::from_bits));
            assert_eq!(g[0].is_infinite(), c[0].is_infinite(), "lane {l}: triangle {node:#x} hit / miss");
            if !c[0].is_infinite() {
                assert!((g[0] / g[1] - c[0] / c[1]).abs() < 1e-4, "lane {l}: t {g:?} vs {c:?}");
                tri_hits += 1;
            }
        }
    }
    assert!(boxes > 10 && tri_hits > 0, "boxes {boxes}, triangle hits {tri_hits}");
}

/// The console's node forms (seen in the console builder's output): a box16 node and a GPURT
/// triangle pair – type 0 = (v0, v1, v2), type 1 = (v1, v3, v2), barycentrics put back in the
/// original vertex order by the triangle id. GPU (HLSL emulation) = CPU mirror, and the
/// barycentrics of a known point come out right.
#[test]
fn gpu_triangle_pair_and_box16_nodes() {
    use crate::gpu::bvh;
    if !gpu_ready() {
        return;
    }
    let base = 0x1000usize;
    let mut mem = vec![0u32; 0x2000 / 4];
    let w = |mem: &mut Vec<u32>, at: usize, vals: &[u32]| mem[(base + at) / 4..(base + at) / 4 + vals.len()].copy_from_slice(vals);
    let ff = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    // corners of a quad in z = 5; triangle 0 = (p0, p1, p2) stored rotated: v0 = p1, v1 = p2,
    // v2 = p0, so its I barycentric (weight of p1) is vertex 0 and J (p2) vertex 1
    let (p0, p1, p2, p3) = ([-1.0f32, -1.0, 5.0], [1.0, -1.0, 5.0], [-1.0, 1.0, 5.0], [1.0, 1.0, 5.0]);
    let pair = 0x40usize;
    w(&mut mem, pair, &ff(&[p1, p2, p0, p3].concat()));
    // triangle 1 = (v1, v3, v2) = (p2, p3, p0), original order (p0, p3, p2): I (p3) is vertex 1
    // of the triple, J (p2) vertex 0. Triangle id: byte 0 = 0x04, byte 1 = 0x01
    w(&mut mem, pair + 48, &[0, 11, 12, 0x0104]);
    // box16 root with the two triangles
    let h = |x: f32| half_bits(x);
    let (t0, t1) = ((pair as u32) >> 3, (pair as u32) >> 3 | 1);
    w(&mut mem, 0, &[t0, t1, 0xFFFF_FFFF, 0xFFFF_FFFF]);
    for k in 0..2 {
        w(&mut mem, 16 + 12 * k, &[h(-1.0) | h(-1.0) << 16, h(4.5) | h(1.0) << 16, h(1.0) | h(5.5) << 16]);
    }
    let root = 4u32; // box16 at 0
    let mut code = encode("IMAGE_BVH_INTERSECT_RAY", "ENC_MIMG", &[("VDATA", 100), ("VADDR", 0), ("SRSRC", 2), ("DMASK", 15)], None).unwrap();
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    st.sgpr[8..12].copy_from_slice(&[(base >> 8) as u32, 1 << 31, u32::MAX, 1 << 24]);
    let mut r = bvh::tests::rng(5);
    let nodes = [root, t0, t1];
    let mut rays = vec![];
    for (l, v) in st.vgpr.iter_mut().enumerate() {
        let node = nodes[l % 3];
        let o = [r(-1.5, 1.5), r(-1.5, 1.5), 0.0];
        let d = [r(-0.1, 0.1), r(-0.1, 0.1), 1.0];
        let inv = d.map(|x| 1.0 / x);
        v[0] = node;
        for (k, x) in [100.0f32, o[0], o[1], o[2], d[0], d[1], d[2], inv[0], inv[1], inv[2]].iter().enumerate() {
            v[1 + k] = x.to_bits();
        }
        rays.push((node, o, d, inv));
    }
    let res = runner::run_code(&code, &st, &mem).unwrap();
    let data: Vec<u8> = mem[base / 4..].iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut checked = 0;
    for (l, &(node, o, d, inv)) in rays.iter().enumerate() {
        let gpu: [u32; 4] = res.vgpr[l][100..104].try_into().unwrap();
        let cpu = bvh::intersect_node(&data, node, 100.0, o, d, inv, true);
        if node == root {
            assert_eq!(gpu, cpu, "lane {l}: box16");
            continue;
        }
        let (g, c) = (gpu.map(f32::from_bits), cpu.map(f32::from_bits));
        assert_eq!(g[0].is_infinite(), c[0].is_infinite(), "lane {l}: hit / miss");
        if c[0].is_infinite() {
            continue;
        }
        for k in 0..4 {
            assert!((g[k] / g[1] - c[k] / c[1]).abs() < 1e-5, "lane {l}: {g:?} vs {c:?}");
        }
        // hit point from the barycentrics in the ORIGINAL order of the stored triangle
        let (t, bi, bj) = (c[0] / c[1], c[2] / c[1], c[3] / c[1]);
        let hit = [0, 1, 2].map(|a| o[a] + t * d[a]);
        if node == t0 {
            let q = [0, 1, 2].map(|a| (1.0 - bi - bj) * p0[a] + bi * p1[a] + bj * p2[a]);
            assert!((0..3).all(|a| (q[a] - hit[a]).abs() < 1e-4), "lane {l}: triangle 0 barycentrics {q:?} vs {hit:?}");
        } else {
            let q = [0, 1, 2].map(|a| (1.0 - bi - bj) * p0[a] + bi * p3[a] + bj * p2[a]);
            assert!((0..3).all(|a| (q[a] - hit[a]).abs() < 1e-4), "lane {l}: triangle 1 barycentrics {q:?} vs {hit:?}");
        }
        checked += 1;
    }
    assert!(checked > 5, "{checked} triangle hits");
}

/// Multi-window `image_bvh64_intersect_ray` (full 64-bit node pointer into UMA window 1 with
/// base = 0, plus 48-bit base in window 1) and axis-aligned grazing ray / NaN-disabled box.
#[test]
fn gpu_bvh64_intersect_ray_across_memory_windows_and_grazing() {
    if !gpu_ready() {
        return;
    }
    let arena = crate::gpu::uma::Uma::with_windows(2, 1 << 20).unwrap();
    let (w0, w1) = (arena.window(0).0 as u64, arena.window(1).0 as u64);
    assert_eq!(w1 - w0, 1 << 32);
    let write_words = |addr: u64, vals: &[u32]| unsafe {
        let p = addr as *mut u32;
        for (k, &v) in vals.iter().enumerate() {
            *p.add(k) = v;
        }
    };
    let ff = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let base_off = 0x1000u64;
    let bvh_addr = w1 + base_off;
    let tri_rel = 0x80u32 >> 3;
    let nan_child = 0xC0u32 >> 3;
    let inv_child = 0x100u32 >> 3;
    // Window 1 root box32 at bvh_addr: child 0 = normal box [-1..1, -1..1, 5..6],
    // child 1 = NaN-disabled box, child 2 = inverted box (mn > mx), child 3 = invalid
    write_words(bvh_addr, &[tri_rel, nan_child, inv_child, u32::MAX]);
    write_words(bvh_addr + 16, &ff(&[-1.0, -1.0, 5.0, 1.0, 1.0, 6.0]));
    write_words(bvh_addr + 40, &ff(&[f32::NAN, -1.0, 2.0, 1.0, 1.0, 3.0]));
    write_words(bvh_addr + 64, &ff(&[2.0, -1.0, 2.0, -2.0, 1.0, 3.0]));
    // Triangle at bvh_addr + 0x80 in z = 5
    write_words(bvh_addr + 0x80, &ff(&[-1.0, -1.0, 5.0, 1.0, -1.0, 5.0, -1.0, 1.0, 5.0]));
    write_words(bvh_addr + 0x80 + 60, &[9]);
    // Poison window 0 at the same low offset: reading window 0 would return bogus child 0xDEAD_BEEF
    write_words(w0 + base_off, &[0xDEAD_BEEF, u32::MAX, u32::MAX, u32::MAX]);
    write_words(w0 + base_off + 16, &ff(&[-100.0, -100.0, 1.0, 100.0, 100.0, 2.0]));

    let mimg = |n: &'static str, vdata: u64, vaddr: u64, srsrc: u64| encode(n, "ENC_MIMG", &[("VDATA", vdata), ("VADDR", vaddr), ("SRSRC", srsrc), ("DMASK", 15)], None).unwrap();
    let mut code = Vec::new();
    // s[8:11] = base 0 (box sort enabled), v[0:1] = full 64-bit node pointer into window 1
    code.extend(mimg("IMAGE_BVH64_INTERSECT_RAY", 100, 0, 2));
    // s[8:11] = base 0, v[20:21] = full 64-bit triangle node pointer in window 1
    code.extend(mimg("IMAGE_BVH64_INTERSECT_RAY", 104, 20, 2));
    // s[12:15] = 48-bit base pointing at window 1 (`bvh_words(bvh_addr, true)`), v40 = 32-bit root
    code.extend(mimg("IMAGE_BVH_INTERSECT_RAY", 108, 40, 3));
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

    let t = translate(&code, &on_gpu(Options { mem_windows: 2, ..Default::default() })).unwrap();
    let dxil = direct_or(&code, &on_gpu(Options { mem_windows: 2, ..Default::default() }), super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).map_err(|e| format!("{e}\n{}", t.hlsl)).unwrap());

    let mut st = KernelState::default();
    st.sgpr[8..12].copy_from_slice(&crate::gpu::desc::bvh_words(0, true));
    st.sgpr[12..16].copy_from_slice(&crate::gpu::desc::bvh_words(bvh_addr, true));
    let root64 = (bvh_addr >> 3) | 5;
    let tri64 = (bvh_addr + 0x80) >> 3;
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        // Even lanes graze the box edge (o.x = -1.0 == mn.x, dx = 0, inv.x = +inf);
        // odd lanes fire through the center (0, 0, 0) along +z.
        let ox = if l % 2 == 0 { -1.0f32 } else { 0.0f32 };
        let ray = [100.0f32, ox, 0.0, 0.0, 0.0, 0.0, 1.0, f32::INFINITY, f32::INFINITY, 1.0];
        let put_ray = |r: &mut Vec<u32>, at: usize| {
            for (k, x) in ray.iter().enumerate() {
                r[at + k] = x.to_bits();
            }
        };
        r[0] = root64 as u32;
        r[1] = (root64 >> 32) as u32;
        put_ray(r, 2);
        r[20] = tri64 as u32;
        r[21] = (tri64 >> 32) as u32;
        put_ray(r, 22);
        r[40] = 5; // relative root box32 at bvh_addr
        put_ray(r, 41);
    }
    let res = runner::run_in_arena(&dxil, &st, &arena).unwrap();
    const F: u32 = u32::MAX;
    for l in 0..64usize {
        let v = &res.vgpr[l];
        let q = |at: usize| [v[at], v[at + 1], v[at + 2], v[at + 3]];
        assert_eq!(q(100), [tri_rel, F, F, F], "lane {l}: 64-bit box32 in window 1 (grazing/NaN/inverted)");
        assert_eq!(q(108), [tri_rel, F, F, F], "lane {l}: 48-bit base box32 in window 1");
        let tri = q(104).map(f32::from_bits);
        assert!(!tri[0].is_infinite() && ((tri[0] / tri[1]) - 5.0).abs() < 1e-4, "lane {l}: 64-bit triangle in window 1 → {tri:?}");
    }
}

#[test]
fn gpu_bvh_node_in_an_unmapped_window_returns_a_miss() {
    if !gpu_ready() {
        return;
    }
    let arena = crate::gpu::uma::Uma::with_windows(2, 1 << 20).unwrap();
    let missing_address = arena.window(1).0 as u64 + (1 << 32) + 0x1000;
    let mut code = encode("IMAGE_BVH64_INTERSECT_RAY", "ENC_MIMG", &[
        ("VDATA", 100), ("VADDR", 0), ("SRSRC", 2), ("DMASK", 15),
    ], None).unwrap();
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let opt = on_gpu(Options { mem_windows: 2, ..Default::default() });
    let hlsl = translate(&code, &opt).unwrap();
    let dxil = direct_or(&code, &opt, super::super::dxc::compile(&hlsl.hlsl, "main", "cs_6_6", &[]).unwrap());
    let mut st = KernelState::default();
    st.sgpr[8..12].copy_from_slice(&crate::gpu::desc::bvh_words(0, true));
    for (lane, regs) in st.vgpr.iter_mut().enumerate() {
        let kind = if lane % 2 == 0 { 5 } else { 0 };
        let node = (missing_address >> 3) | kind;
        regs[0] = node as u32;
        regs[1] = (node >> 32) as u32;
        let ray = [10.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, f32::INFINITY, f32::INFINITY];
        for (i, v) in ray.into_iter().enumerate() {
            regs[2 + i] = v.to_bits();
        }
    }
    let res = runner::run_in_arena(&dxil, &st, &arena).unwrap();
    for (lane, regs) in res.vgpr.iter().enumerate() {
        let expected = if lane % 2 == 0 { [u32::MAX; 4] } else { [0x7f80_0000, 0x3f80_0000, 0, 0] };
        assert_eq!(&regs[100..104], &expected, "lane {lane}");
    }
}

/// `image_bvh_intersect_ray` descriptor options and ray validation across both HLSL and Direct DXIL:
/// - box-grow ULP expansion (word 1 bits [30:23]) expands valid box32/box16 bounds without
///   activating inverted or NaN-disabled boxes;
/// - NaN in origin/dir/inv/tmax or Inf in origin produces a clean miss for boxes and triangles;
/// - triangle return mode 0 (word 3 bit 24 == 0) returns `(t_num, t_denom, triangle_id + type, hit_status)`
///   while mode 1 (bit 24 == 1) returns `(t_num, t_denom, i_num, j_num)`.
#[test]
fn gpu_bvh_box_grow_nan_inactivation_and_tri_mode0() {
    if !gpu_ready() {
        return;
    }
    let base = 0x1000usize;
    let mut mem = vec![0u32; 0x2000 / 4];
    let w = |mem: &mut Vec<u32>, at: usize, vals: &[u32]| mem[(base + at) / 4..(base + at) / 4 + vals.len()].copy_from_slice(vals);
    let ff = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();

    // Box32 at 0: child 0 = [1.0..2.0, -1.0..1.0, 5.0..6.0], child 1 = inverted (mn > mx by 1 ULP),
    // child 2 = NaN-disabled box, child 3 = invalid.
    let c0 = 0x100u32 >> 3;
    let c1 = 0x140u32 >> 3;
    let c2 = 0x180u32 >> 3;
    let inv_lo = f32::from_bits(1.0f32.to_bits() + 1);
    w(&mut mem, 0, &[c0, c1, c2, u32::MAX]);
    w(&mut mem, 16, &ff(&[1.0, -1.0, 5.0, 2.0, 1.0, 6.0]));
    w(&mut mem, 40, &ff(&[inv_lo, -1.0, 5.0, 1.0, 1.0, 6.0]));
    w(&mut mem, 64, &ff(&[f32::NAN, -1.0, 5.0, 2.0, 1.0, 6.0]));

    // Box16 at 0x80: child 0 = [1.0..2.0, -1.0..1.0, 5.0..6.0].
    let h = |x: f32| half_bits(x);
    w(&mut mem, 0x80, &[c0, u32::MAX, u32::MAX, u32::MAX]);
    w(&mut mem, 0x90, &[h(1.0) | (h(-1.0) << 16), h(5.0) | (h(2.0) << 16), h(1.0) | (h(6.0) << 16)]);

    // Triangle node at 0xC0: type 0 = (v0, v1, v2) and type 1 = (v1, v3, v2) in z = 5.
    // triangle_id dword @60 = 0x0909_0909 (plain vertex order for all 4 slots).
    w(&mut mem, 0xC0, &ff(&[-1.0, -1.0, 5.0, 1.0, -1.0, 5.0, -1.0, 1.0, 5.0, 1.0, 1.0, 5.0]));
    let tri_id_word = 0x0909_0909u32;
    w(&mut mem, 0xC0 + 60, &[tri_id_word]);

    let root32 = 5u32;
    let root16 = (0x80u32 >> 3) | 4;
    let tri0 = 0xC0u32 >> 3;
    let tri1 = tri0 | 1;

    let mimg = |vdata: u64, vaddr: u64, srsrc: u64| encode("IMAGE_BVH_INTERSECT_RAY", "ENC_MIMG", &[("VDATA", vdata), ("VADDR", vaddr), ("SRSRC", srsrc), ("DMASK", 15)], None).unwrap();
    let mut code = Vec::new();
    // srsrc 2 (s[8:11]): grow = 0, mode 0 (d3 = 0)
    // srsrc 3 (s[12:15]): grow = 4 ULPs, mode 1 (d3 = 1 << 24)
    code.extend(mimg(100, 0, 2));  // box32, grow=0
    code.extend(mimg(104, 0, 3));  // box32, grow=4
    code.extend(mimg(108, 20, 2)); // box16, grow=0
    code.extend(mimg(112, 20, 3)); // box16, grow=4
    code.extend(mimg(116, 40, 2)); // tri, mode 0
    code.extend(mimg(120, 40, 3)); // tri, mode 1
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

    let mut st = KernelState::default();
    st.sgpr[8..12].copy_from_slice(&[(base >> 8) as u32, 1 << 31, u32::MAX, 0]);
    st.sgpr[12..16].copy_from_slice(&[(base >> 8) as u32, (1 << 31) | (4 << 23), u32::MAX, 1 << 24]);

    let x_miss_3ulp = f32::from_bits(1.0f32.to_bits() - 3);
    let x_miss_6ulp = f32::from_bits(1.0f32.to_bits() - 6);
    let x_hi_3ulp = f32::from_bits(2.0f32.to_bits() + 3);
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let (box_ray, tri_node, tri_ray) = match l % 10 {
            // 0: 3 ULPs below mn.x -> misses grow=0, hits grow=4
            0 => ([100.0, x_miss_3ulp, 0.0, 0.0, 0.0, 0.0, 1.0, f32::INFINITY, f32::INFINITY, 1.0], tri0, [100.0, -0.25, -0.25, 0.0, 0.0, 0.0, 1.0, f32::INFINITY, f32::INFINITY, 1.0]),
            // 1: 6 ULPs below mn.x -> misses both grow=0 and grow=4
            1 => ([100.0, x_miss_6ulp, 0.0, 0.0, 0.0, 0.0, 1.0, f32::INFINITY, f32::INFINITY, 1.0], tri1, [100.0, 0.25, 0.25, 0.0, 0.0, 0.0, 1.0, f32::INFINITY, f32::INFINITY, 1.0]),
            // 2: 3 ULPs above mx.x -> misses grow=0, hits grow=4
            2 => ([100.0, x_hi_3ulp, 0.0, 0.0, 0.0, 0.0, 1.0, f32::INFINITY, f32::INFINITY, 1.0], tri0, [100.0, 5.0, 5.0, 0.0, 0.0, 0.0, 1.0, f32::INFINITY, f32::INFINITY, 1.0]),
            // 3: NaN origin -> clean miss on both box and triangle
            3 => ([100.0, f32::NAN, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], tri0, [100.0, f32::NAN, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
            // 4: +Inf origin -> clean miss
            4 => ([100.0, f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], tri0, [100.0, f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
            // 5: -Inf origin -> clean miss
            5 => ([100.0, f32::NEG_INFINITY, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], tri0, [100.0, f32::NEG_INFINITY, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
            // 6: NaN dir -> clean miss
            6 => ([100.0, 1.5, 0.0, 0.0, f32::NAN, 0.0, 1.0, 1.0, 1.0, 1.0], tri0, [100.0, 0.0, 0.0, 0.0, f32::NAN, 0.0, 1.0, 1.0, 1.0, 1.0]),
            // 7: NaN inv_dir -> clean miss
            7 => ([100.0, 1.5, 0.0, 0.0, 0.0, 0.0, 1.0, f32::NAN, f32::INFINITY, 1.0], tri0, [100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, f32::NAN, f32::INFINITY, 1.0]),
            // 8: NaN tmax -> clean miss
            8 => ([f32::NAN, 1.5, 0.0, 0.0, 0.0, 0.0, 1.0, f32::INFINITY, f32::INFINITY, 1.0], tri0, [f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, f32::INFINITY, f32::INFINITY, 1.0]),
            // 9: normal hit with finite origin and +inf inv on zero-dir axes
            _ => ([100.0, 1.5, 0.0, 0.0, 0.0, 0.0, 1.0, f32::INFINITY, f32::INFINITY, 1.0], tri0, [100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, f32::INFINITY, f32::INFINITY, 1.0]),
        };
        let put = |r: &mut Vec<u32>, at: usize, node: u32, ray: [f32; 10]| {
            r[at] = node;
            for (k, x) in ray.into_iter().enumerate() {
                r[at + 1 + k] = x.to_bits();
            }
        };
        put(r, 0, root32, box_ray);
        put(r, 20, root16, box_ray);
        put(r, 40, tri_node, tri_ray);
    }

    let opt = on_gpu(Options::default());
    let hlsl = translate(&code, &opt).unwrap();
    let hlsl_dxil = super::super::dxc::compile(&hlsl.hlsl, "main", "cs_6_6", &[]).map_err(|e| format!("{e}\n{}", hlsl.hlsl)).unwrap();
    let direct_dxil = crate::gpu::dxil::kernel::translate(
        &code,
        crate::gpu::dxil::kernel::KernelOptions { wave64: true, split: opt.split_wave64, mem_windows: 1, sampler_base: 0 },
    )
    .unwrap();

    const F: u32 = u32::MAX;
    const TRI_MISS: [u32; 4] = [0x7F80_0000, 0x3F80_0000, 0, 0];
    for (backend, dxil) in [("hlsl", hlsl_dxil), ("direct-dxil", direct_dxil)] {
        let res = runner::run(&dxil, &st, &mem).unwrap();
        for l in 0..64usize {
            let v = &res.vgpr[l];
            let q = |at: usize| [v[at], v[at + 1], v[at + 2], v[at + 3]];
            match l % 10 {
                0 | 2 => {
                    assert_eq!(q(100), [F, F, F, F], "{backend} lane {l}: box32 grow=0 misses by 3 ULPs");
                    assert_eq!(q(104), [c0, F, F, F], "{backend} lane {l}: box32 grow=4 hits c0 only (inverted/NaN stay invalid)");
                    assert_eq!(q(108), [F, F, F, F], "{backend} lane {l}: box16 grow=0 misses by 3 ULPs");
                    assert_eq!(q(112), [c0, F, F, F], "{backend} lane {l}: box16 grow=4 hits c0");
                }
                1 => {
                    assert_eq!(q(100), [F, F, F, F], "{backend} lane {l}: box32 grow=0 misses by 6 ULPs");
                    assert_eq!(q(104), [F, F, F, F], "{backend} lane {l}: box32 grow=4 still misses by 6 ULPs");
                    assert_eq!(q(108), [F, F, F, F], "{backend} lane {l}: box16 grow=0 misses by 6 ULPs");
                    assert_eq!(q(112), [F, F, F, F], "{backend} lane {l}: box16 grow=4 still misses by 6 ULPs");
                }
                3..=8 => {
                    assert_eq!(q(100), [F, F, F, F], "{backend} lane {l}: invalid ray misses box32 (grow=0)");
                    assert_eq!(q(104), [F, F, F, F], "{backend} lane {l}: invalid ray misses box32 (grow=4)");
                    assert_eq!(q(108), [F, F, F, F], "{backend} lane {l}: invalid ray misses box16 (grow=0)");
                    assert_eq!(q(112), [F, F, F, F], "{backend} lane {l}: invalid ray misses box16 (grow=4)");
                    assert_eq!(q(116), TRI_MISS, "{backend} lane {l}: invalid ray misses triangle (mode 0)");
                    assert_eq!(q(120), TRI_MISS, "{backend} lane {l}: invalid ray misses triangle (mode 1)");
                }
                _ => {
                    assert_eq!(q(100), [c0, F, F, F], "{backend} lane {l}: valid ray hits box32");
                    assert_eq!(q(108), [c0, F, F, F], "{backend} lane {l}: valid ray hits box16");
                }
            }
            match l % 10 {
                0 | 9 => {
                    let m0 = q(116);
                    let m1 = q(120);
                    assert_eq!(m0[0], m1[0], "{backend} lane {l}: mode 0 & 1 share t_num");
                    assert_eq!(m0[1], m1[1], "{backend} lane {l}: mode 0 & 1 share t_denom");
                    assert!(((f32::from_bits(m0[0]) / f32::from_bits(m0[1])) - 5.0).abs() < 1e-4);
                    assert_eq!(m0[2], tri_id_word, "{backend} lane {l}: mode 0 type 0 returns triangle_id + 0");
                    assert_eq!(m0[3], 1, "{backend} lane {l}: mode 0 hit_status == 1");
                }
                1 => {
                    let m0 = q(116);
                    let m1 = q(120);
                    assert_eq!(m0[0], m1[0], "{backend} lane {l}: mode 0 & 1 share t_num (tri1)");
                    assert_eq!(m0[1], m1[1], "{backend} lane {l}: mode 0 & 1 share t_denom (tri1)");
                    assert_eq!(m0[2], tri_id_word + 1, "{backend} lane {l}: mode 0 type 1 returns triangle_id + 1");
                    assert_eq!(m0[3], 1, "{backend} lane {l}: mode 0 tri1 hit_status == 1");
                }
                2 => {
                    assert_eq!(q(116), TRI_MISS, "{backend} lane {l}: mode 0 geometric miss");
                    assert_eq!(q(120), TRI_MISS, "{backend} lane {l}: mode 1 geometric miss");
                }
                _ => {}
            }
        }
    }
}

#[test]
fn gpu_bvh_triangle_types_2_and_3() {
    if !gpu_ready() {
        return;
    }
    let base = 0x1000usize;
    let mut mem = vec![0u32; 0x2000 / 4];
    let w = |mem: &mut Vec<u32>, at: usize, vals: &[u32]| mem[(base + at) / 4..(base + at) / 4 + vals.len()].copy_from_slice(vals);
    let ff = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    // 5 vertices at byte 0x100: v0=(0,0,1), v1=(2,0,1), v2=(1,2,1), v3=(3,2,2), v4=(1,4,3)
    w(&mut mem, 0x100, &ff(&[0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 1.0, 2.0, 1.0, 3.0, 2.0, 2.0, 1.0, 4.0, 3.0]));
    w(&mut mem, 0x100 + 60, &[0x0909_0909]);
    let node_base = 0x100u32 >> 3;
    let (node2, node3) = (node_base | 2, node_base | 3);

    let mimg = |n: &'static str, vdata: u64, vaddr: u64| encode(n, "ENC_MIMG", &[("VDATA", vdata), ("VADDR", vaddr), ("SRSRC", 2), ("DMASK", 15)], None).unwrap();
    let mut code = Vec::new();
    code.extend(mimg("IMAGE_BVH_INTERSECT_RAY", 100, 0));  // type 2 hit
    code.extend(mimg("IMAGE_BVH_INTERSECT_RAY", 104, 20)); // type 3 hit
    code.extend(mimg("IMAGE_BVH_INTERSECT_RAY", 108, 40)); // type 2 miss at type 0's center
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

    let mut st = KernelState::default();
    st.sgpr[8..12].copy_from_slice(&[(base >> 8) as u32, 0, u32::MAX, 1 << 24]);
    let set_ray = |r: &mut Vec<u32>, at: usize, node: u32, ox: f32, oy: f32| {
        r[at] = node;
        let v = [100.0f32, ox, oy, 0.0, 0.0, 0.0, 1.0, f32::INFINITY, f32::INFINITY, 1.0];
        for (k, x) in v.iter().enumerate() {
            r[at + 1 + k] = x.to_bits();
        }
    };
    for r in st.vgpr.iter_mut() {
        set_ray(r, 0, node2, 5.0 / 3.0, 8.0 / 3.0);
        set_ray(r, 20, node3, 2.0 / 3.0, 2.0);
        set_ray(r, 40, node2, 1.0, 0.5);
    }
    let res = runner::run_code(&code, &st, &mem).unwrap();
    let v = &res.vgpr[0];
    let hit2 = [v[100], v[101], v[102], v[103]].map(f32::from_bits);
    let hit3 = [v[104], v[105], v[106], v[107]].map(f32::from_bits);
    let miss2 = [v[108], v[109], v[110], v[111]].map(f32::from_bits);
    assert!(hit2[0].is_finite() && (hit2[0] / hit2[1] - 2.0).abs() < 1e-4, "gpu type 2 hit: {hit2:?}");
    assert!(hit3[0].is_finite() && (hit3[0] / hit3[1] - 5.0 / 3.0).abs() < 1e-4, "gpu type 3 hit: {hit3:?}");
    assert!(miss2[0].is_infinite(), "gpu type 2 must miss type 0's interior: {miss2:?}");
}

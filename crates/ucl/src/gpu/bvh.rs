//! Acceleration structures in the console's format: the RDNA2 nodes `image_bvh(64)_intersect_ray`
//! reads (as the recompiler's `bvh_intersect` emulates them) plus what the game's ray tracing
//! shaders read themselves (`CS_RTShadowTrace*`, see HANDOFF):
//! * the structure starts with a 256-byte header; dword @0x30 = root node id; node ids are
//!   (offset from the structure's start / 8) | type, nodes 64-byte aligned, root always a box;
//! * box32 (type 5), 128 B: child ids u32[4] (unused = 0xFFFFFFFF), then per child
//!   min xyz, max xyz (f32) at 16 + 24·k;
//! * box16 (type 4), 64 B: child ids, then per child min / max as half floats (12 B) – read,
//!   not built;
//! * triangle (types 0 / 1), 64 B, AMD GPURT gfx10 layout (confirmed on the console builder's
//!   own output): a pair of triangles, v0..v3 (f32 xyz), type 0 = (v0, v1, v2), type 1 =
//!   (v1, v3, v2); @48 = geometry index << 8 | triangle 1 present << 7 | opaque (box nodes
//!   point at type 0 only; the game's shader tests type 1 next when bit 7 is set and uses
//!   bit 0 for the opaque decision); @52 / @56 primitive index (within its geometry) of
//!   triangle 0 / 1;
//!   @60 triangle id: per triangle a byte, bits 1:0 / 3:2 = which vertex the I / J barycentric
//!   belongs to, bit 7 opaque. One triangle per node here (triangle id 9 = no rotation);
//! * instance (type 6), 128 B, traversed by shader code: @48 id (24 b) | mask << 24,
//!   @52 hit group contribution (24 b) | flags << 24, @56 bottom-level root id (30 b) | bit 31 =
//!   transform is a pure translation, @60 bottom-level address >> 8, @64 world → object as
//!   [t.xyz, row 0, row 1, row 2]. Assumed (not read by the shaders seen): @0 object → world
//!   3×4 as in D3D12_RAYTRACING_INSTANCE_DESC; @112..127 zero.
//!
//! The console builder reports sizes for exactly these node sizes plus 4 bytes of parent
//! pointers per 64 bytes of nodes (`tests/console_dlls_e2e.rs`). A title's traversal loop reads
//! the parent of node `n` (when its short stack runs out) at the dword
//! `base + 4·((n >> 3) − (header@52 >> 6 − header@56 >> 2))`; the builder here does not write them.
//!
//! Top-down build: median split of the leaf box centroids on the longest axis, twice per box
//! node (4 children), one triangle / instance per leaf.

pub const BOX32: u32 = 5;
pub const INSTANCE: u32 = 6;
pub const INVALID: u32 = u32::MAX;
pub const HEADER_BYTES: usize = 256;
/// Compact header size (128 B) used by single-root structures with `h52 == 0x80` and root at `+0x80`.
const COMPACT_HEADER_BYTES: usize = 128;
/// Dehydrated/compressed (`0x81020006` family) BLAS header size (64 B = `0x40`).
const COMPRESSED_HEADER_BYTES: usize = 64;
/// header dword holding the root node id
pub const ROOT_AT: usize = 0x30;
const BOX_BYTES: usize = 128;
const TRI_BYTES: usize = 64;
const INSTANCE_BYTES: usize = 128;
/// triangle id byte: I = vertex 1, J = vertex 2 (no rotation)
const TRI_ID_PLAIN: u32 = 9;

pub type Triangle = [[f32; 3]; 3];
pub type Aabb = ([f32; 3], [f32; 3]);

/// A built structure: bytes to place at a 256-byte aligned GPU address (descriptor word 0 =
/// address >> 8)
pub struct Bvh {
    pub data: Vec<u8>,
    pub root: u32,
}

/// One top-level instance (D3D12_RAYTRACING_INSTANCE_DESC plus the bottom level's root and bounds)
#[derive(Clone, Debug)]
pub struct Instance {
    /// object → world, row-major 3×4
    pub transform: [[f32; 4]; 3],
    pub id: u32,
    pub mask: u8,
    pub contribution: u32,
    pub flags: u8,
    /// GPU address of the bottom level (256-byte aligned), its root id and its local bounds
    pub blas_address: u64,
    pub blas_root: u32,
    pub blas_bounds: Aabb,
}

/// Worst-case console acceleration structure size (bytes) matching `XboxBvhBuilder.dll`'s
/// `GetRaytracingAccelerationStructurePrebuildInfo`: 256-byte header, `leaf_count` leaves
/// (64 B triangles for BLAS, 128 B instances for TLAS), `max(leaf_count, 2) - 1` box32 nodes
/// (128 B), plus 4 bytes of parent pointers per 64 bytes of nodes, rounded up to 1 KiB.
pub fn prebuild_size(leaf_count: u64, top_level: bool) -> u64 {
    let leaf = if top_level { INSTANCE_BYTES as u64 } else { TRI_BYTES as u64 };
    let nodes = leaf_count * leaf + (leaf_count.max(2) - 1) * BOX_BYTES as u64;
    (HEADER_BYTES as u64 + nodes + nodes / 64 * 4).div_ceil(1024) * 1024
}

/// Whether a console BVH header has bit 24 ("compressed / dehydrated", as stored before
/// GPU rehydration) set in dword 0.
pub fn is_compressed_header(data: &[u8]) -> bool {
    data.len() >= 4 && ((word(data, 0) >> 24) & 1) != 0
}

/// Diagnostic details of a rejected compressed (`0x81020006` family / bit 24 set) bottom-level
/// header encountered during a walk, capturing the failing invariant and header dwords (`w0`,
/// `w4`, `w12`, `w40`, `w48`, `w52`, `w56`) without falling through to the generic child walker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompressedHdrReject {
    pub level_va: u64,
    pub reject_reason: &'static str,
    pub w0: u32,
    pub w4: u32,
    pub w12: u32,
    pub w40: u32,
    pub w48: u32,
    pub w52: u32,
    pub w56: u32,
}

/// Validates a compressed (dehydrated) bottom-level acceleration structure header (`0x81020006`
/// family: version 6, bit 24 compressed, bit 31 BLAS) and returns its exact total byte size
/// `(totalSizeIn64BNodes + 1) * 64`, or a static rejection reason identifying the failing check.
///
/// Layout confirmed across both even- and odd-leaf-count hardware headers:
/// - `w52` (`off_leaves`) is **absolute** from byte 0 (`64 <= w52 <= total_bytes`, 64-byte
///   aligned), preceded by the parent table `[64 .. w52)` when `w52 > 64`.
/// - `w40` (`off_hier`) is **absolute** from byte 0 and **128-byte aligned** (box32 hierarchy
///   alignment), satisfying `w40 == (w52 + w12 * 64).next_multiple_of(128) <= total_bytes`
///   (exact `w52 + w12 * 64` when `w52 + w12 * 64` is 128-byte aligned, `+64` pad otherwise).
pub fn compressed_blas_bytes_checked(hdr: &[u8]) -> Result<u64, &'static str> {
    if hdr.len() < COMPRESSED_HEADER_BYTES {
        return Err("short_header");
    }
    if (word(hdr, 0) & 0x8100_FFFF) != 0x8100_0006 {
        return Err("bad_w0");
    }
    let total_bytes = (word(hdr, 4) as u64)
        .checked_add(1)
        .and_then(|n| n.checked_mul(64))
        .ok_or("total_bytes_overflow")?;
    if !(128..=WALK_SPAN).contains(&total_bytes) {
        return Err("total_bytes_oob");
    }
    let off_leaves = word(hdr, 52) as u64;
    if !(COMPRESSED_HEADER_BYTES as u64..=total_bytes).contains(&off_leaves) {
        return Err("off_leaves_oob");
    }
    if off_leaves % 64 != 0 {
        return Err("off_leaves_unaligned");
    }
    let num_leaves = word(hdr, 12) as u64;
    let leaf_bytes = num_leaves.checked_mul(64).ok_or("leaf_bytes_overflow")?;
    let off_hier = word(hdr, 40) as u64;
    if off_hier > total_bytes {
        return Err("off_hier_oob");
    }
    let expected_hier = off_leaves
        .checked_add(leaf_bytes)
        .and_then(|end| end.checked_next_multiple_of(128));
    if expected_hier != Some(off_hier) {
        return Err("off_hier_mismatch");
    }
    let root = word(hdr, ROOT_AT);
    if root != INVALID {
        let root_off = node_at(root) as u64;
        if !(COMPRESSED_HEADER_BYTES as u64..=total_bytes - 64).contains(&root_off) {
            return Err("root_off_oob");
        }
    }
    Ok(total_bytes)
}

/// Validates a compressed (dehydrated) bottom-level acceleration structure header (`0x81020006`
/// family: version 6, bit 24 compressed, bit 31 BLAS) and returns its exact total byte size
/// `(totalSizeIn64BNodes + 1) * 64`.
///
/// Returns `None` if `hdr` is shorter than 64 bytes or fails any structural invariant check.
pub fn compressed_blas_bytes(hdr: &[u8]) -> Option<u64> {
    compressed_blas_bytes_checked(hdr).ok()
}

/// Bottom level over `tris`; `geometry` goes to every triangle node.
pub fn build(tris: &[Triangle], geometry: u32) -> Bvh {
    let bounds: Vec<Aabb> = tris.iter().map(|t| bounds(t.iter().copied())).collect();
    let leaf = |i: usize, out: &mut [u8]| {
        let v: Vec<u32> = tris[i].iter().flatten().map(|x| x.to_bits()).collect();
        put(out, 0, &v);
        // single triangle (bit 7 clear), opaque
        put(out, 48, &[geometry << 8 | 1, i as u32, INVALID, TRI_ID_PLAIN | 1 << 7]);
        0
    };
    Builder { data: Vec::new(), bounds, leaf_bytes: TRI_BYTES, leaf: &leaf }.finish()
}

/// Top level over `instances`.
pub fn build_top(instances: &[Instance]) -> Bvh {
    let bounds: Vec<Aabb> = instances.iter().map(|i| transform_aabb(&i.transform, i.blas_bounds)).collect();
    let leaf = |i: usize, out: &mut [u8]| {
        let inst = &instances[i];
        let m = &inst.transform;
        let o2w: Vec<u32> = m.iter().flatten().map(|x| x.to_bits()).collect();
        put(out, 0, &o2w);
        let translation_only = (0..3).all(|r| (0..3).all(|c| m[r][c] == if r == c { 1.0 } else { 0.0 }));
        put(
            out,
            48,
            &[
                inst.id & 0xFF_FFFF | (inst.mask as u32) << 24,
                inst.contribution & 0xFF_FFFF | (inst.flags as u32) << 24,
                inst.blas_root & 0x3FFF_FFFF | (translation_only as u32) << 31,
                (inst.blas_address >> 8) as u32,
            ],
        );
        let w2o: Vec<u32> = world_to_object(m).iter().map(|x| x.to_bits()).collect();
        put(out, 64, &w2o);
        INSTANCE
    };
    Builder { data: Vec::new(), bounds, leaf_bytes: INSTANCE_BYTES, leaf: &leaf }.finish()
}

/// A structure no ray hits: its root a box32 node with no child (a top or bottom level alike).
pub fn empty() -> Bvh {
    let mut data = vec![0; HEADER_BYTES + BOX_BYTES];
    let root = (HEADER_BYTES / 8) as u32 | BOX32;
    put(&mut data, ROOT_AT, &[root]);
    put(&mut data, HEADER_BYTES, &[INVALID; 4]);
    Bvh { data, root }
}

fn put(out: &mut [u8], at: usize, words: &[u32]) {
    for (k, w) in words.iter().enumerate() {
        out[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
    }
}

struct Builder<'a> {
    data: Vec<u8>,
    bounds: Vec<Aabb>,
    leaf_bytes: usize,
    /// writes leaf `i` into its zeroed node bytes, returns the node type
    leaf: &'a dyn Fn(usize, &mut [u8]) -> u32,
}

impl Builder<'_> {
    fn finish(mut self) -> Bvh {
        self.data = vec![0; HEADER_BYTES];
        let mut idx: Vec<u32> = (0..self.bounds.len() as u32).collect();
        let root = if idx.is_empty() { INVALID } else { self.node(&mut idx, true) };
        let mut data = self.data;
        put(&mut data, ROOT_AT, &[root]);
        Bvh { data, root }
    }

    fn alloc(&mut self, n: usize) -> usize {
        let at = self.data.len();
        self.data.resize(at + n, 0);
        at
    }

    fn node(&mut self, idx: &mut [u32], root: bool) -> u32 {
        if idx.len() == 1 && !root {
            let at = self.alloc(self.leaf_bytes);
            let ty = (self.leaf)(idx[0] as usize, &mut self.data[at..at + self.leaf_bytes]);
            return (at / 8) as u32 | ty;
        }
        let at = self.alloc(BOX_BYTES);
        let boxes = std::mem::take(&mut self.bounds);
        let groups: Vec<&mut [u32]> = if idx.len() <= 4 {
            idx.chunks_mut(1).collect()
        } else {
            let (a, b) = split(&boxes, idx);
            let (a1, a2) = split(&boxes, a);
            let (b1, b2) = split(&boxes, b);
            vec![a1, a2, b1, b2]
        };
        let mut children = [INVALID; 4];
        let mut ranges = vec![];
        for (k, g) in groups.into_iter().enumerate() {
            let (mn, mx) = bounds(g.iter().flat_map(|&i| [boxes[i as usize].0, boxes[i as usize].1]));
            let b: Vec<u32> = mn.iter().chain(&mx).map(|x| x.to_bits()).collect();
            put(&mut self.data, at + 16 + 24 * k, &b);
            ranges.push((k, g));
        }
        self.bounds = boxes;
        for (k, g) in ranges {
            children[k] = self.node(g, false);
        }
        put(&mut self.data, at, &children);
        (at / 8) as u32 | BOX32
    }
}

fn bounds(points: impl Iterator<Item = [f32; 3]>) -> Aabb {
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in points {
        for a in 0..3 {
            mn[a] = mn[a].min(p[a]);
            mx[a] = mx[a].max(p[a]);
        }
    }
    (mn, mx)
}

/// halves at the median box centroid along the longest centroid extent
fn split<'s>(boxes: &[Aabb], idx: &'s mut [u32]) -> (&'s mut [u32], &'s mut [u32]) {
    let c = |i: u32, a: usize| boxes[i as usize].0[a] + boxes[i as usize].1[a];
    let (mn, mx) = bounds(idx.iter().map(|&i| [0, 1, 2].map(|a| c(i, a))));
    let axis = (0..3).max_by(|&a, &b| (mx[a] - mn[a]).total_cmp(&(mx[b] - mn[b]))).unwrap();
    let mid = idx.len() / 2;
    idx.select_nth_unstable_by(mid, |&a, &b| c(a, axis).total_cmp(&c(b, axis)));
    idx.split_at_mut(mid)
}

fn apply(m: &[[f32; 4]; 3], p: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|r| m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3])
}

fn transform_aabb(m: &[[f32; 4]; 3], (mn, mx): Aabb) -> Aabb {
    bounds((0..8).map(|k| apply(m, [if k & 1 == 0 { mn[0] } else { mx[0] }, if k & 2 == 0 { mn[1] } else { mx[1] }, if k & 4 == 0 { mn[2] } else { mx[2] }])))
}

/// inverse of an affine object → world, in the instance node's order [t, row 0, row 1, row 2]
fn world_to_object(m: &[[f32; 4]; 3]) -> [f32; 12] {
    let a = |r: usize, c: usize| m[r][c] as f64;
    let det = a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)) - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0)) + a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
    let inv = [
        [a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1), a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2), a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1)],
        [a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2), a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0), a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2)],
        [a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0), a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1), a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0)],
    ]
    .map(|row| row.map(|x| x / det));
    let t = [0, 1, 2].map(|r| -(inv[r][0] * a(0, 3) + inv[r][1] * a(1, 3) + inv[r][2] * a(2, 3)));
    let mut out = [0f32; 12];
    for r in 0..3 {
        out[r] = t[r] as f32;
        for c in 0..3 {
            out[3 + 3 * r + c] = inv[r][c] as f32;
        }
    }
    out
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Möller–Trumbore as the triangle node returns it: (t·det, det, i·det, j·det), `None` = miss
pub fn triangle_hit(v: &Triangle, o: [f32; 3], d: [f32; 3]) -> Option<[f32; 4]> {
    let (e1, e2) = (sub(v[1], v[0]), sub(v[2], v[0]));
    let p = cross(d, e2);
    let det = dot(e1, p);
    let sv = sub(o, v[0]);
    let q = cross(sv, e1);
    let (i, j, t) = (dot(sv, p), dot(d, q), dot(e2, q));
    let hit = if det > 0.0 {
        i >= 0.0 && j >= 0.0 && i + j <= det
    } else {
        det < 0.0 && i <= 0.0 && j <= 0.0 && i + j >= det
    };
    hit.then_some([t, det, i, j])
}

fn word(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(data[at..at + 4].try_into().unwrap())
}
fn vec3(data: &[u8], at: usize) -> [f32; 3] {
    [0, 1, 2].map(|k| f32::from_bits(word(data, at + 4 * k)))
}
fn node_at(node: u32) -> usize {
    ((node & !7) as usize) << 3
}

fn half(h: u32) -> f32 {
    let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 0x1F, h & 0x3FF);
    let v = match e {
        0 => m as f32 * (2.0f32).powi(-24),
        31 => if m == 0 { f32::INFINITY } else { f32::NAN },
        _ => f32::from_bits((e + 112) << 23 | m << 13),
    };
    if s == 1 { -v } else { v }
}

/// One `image_bvh_intersect_ray` on the CPU, same results as the HLSL emulation: box32 /
/// box16 → child ids hit within `tmax` (closest first when `sort`), triangle → (t·det, det,
/// I·det, J·det) bits (barycentrics in the original vertex order) or (inf, 1, 0, 0); other
/// types → 0xFFFFFFFF ×4.
pub fn intersect_node(data: &[u8], node: u32, tmax: f32, o: [f32; 3], d: [f32; 3], inv: [f32; 3], sort: bool) -> [u32; 4] {
    let at = node_at(node);
    match node & 7 {
        4 | BOX32 => {
            let mut hits = [(f32::INFINITY, INVALID); 4];
            for (k, h) in hits.iter_mut().enumerate() {
                let child = word(data, at + 4 * k);
                let (mn, mx) = if node & 7 == BOX32 {
                    (vec3(data, at + 16 + 24 * k), vec3(data, at + 28 + 24 * k))
                } else {
                    let w = [0, 1, 2].map(|j| word(data, at + 16 + 12 * k + 4 * j));
                    ([half(w[0]), half(w[0] >> 16), half(w[1])], [half(w[1] >> 16), half(w[2]), half(w[2] >> 16)])
                };
                let mut valid = child != INVALID && child != 0 && (0..3).all(|a| mn[a] <= mx[a]);
                let (mut a, mut b) = (f32::NEG_INFINITY, f32::INFINITY);
                for axis in 0..3 {
                    let (lo, hi) = if inv[axis].is_infinite() {
                        if o[axis] >= mn[axis] && o[axis] <= mx[axis] {
                            (f32::NEG_INFINITY, f32::INFINITY)
                        } else {
                            (f32::INFINITY, f32::NEG_INFINITY)
                        }
                    } else {
                        let t1 = (mn[axis] - o[axis]) * inv[axis];
                        let t2 = (mx[axis] - o[axis]) * inv[axis];
                        if t1.is_nan() || t2.is_nan() {
                            valid = false;
                            break;
                        }
                        (t1.min(t2), t1.max(t2))
                    };
                    a = a.max(lo);
                    b = b.min(hi);
                }
                if valid && a <= b && b >= 0.0 && a <= tmax {
                    *h = (a, child);
                }
            }
            if sort {
                for (i, j) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                    if hits[j].0 < hits[i].0 {
                        hits.swap(i, j);
                    }
                }
            }
            hits.map(|h| h.1)
        }
        0..=3 => {
            let ty = node & 7;
            let (o0, o1, o2) = match ty {
                0 => (0, 12, 24),
                1 => (12, 36, 24),
                2 => (24, 36, 48),
                _ => (24, 48, 0),
            };
            let v = [vec3(data, at + o0), vec3(data, at + o1), vec3(data, at + o2)];
            match triangle_hit(&v, o, d) {
                Some([t, det, i, j]) => {
                    let bc = [det - i - j, i, j, 0.0];
                    let id = word(data, at + 60) >> (8 * ty);
                    [t, det, bc[(id & 3) as usize], bc[((id >> 2) & 3) as usize]].map(f32::to_bits)
                }
                None => [f32::INFINITY.to_bits(), 1.0f32.to_bits(), 0, 0],
            }
        }
        _ => [INVALID; 4],
    }
}

/// closest hit (t, primitive, instance id) below `root`; instance nodes go to `instance`
fn closest(data: &[u8], root: u32, o: [f32; 3], d: [f32; 3], tmax: f32, instance: &mut dyn FnMut(&[u8], u32, f32) -> Option<(f32, u32, u32)>) -> Option<(f32, u32, u32)> {
    let inv = d.map(|x| 1.0 / x);
    let mut best: Option<(f32, u32, u32)> = None;
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if n == INVALID {
            continue;
        }
        let limit = best.map_or(tmax, |b| b.0);
        match n & 7 {
            INSTANCE => {
                if let Some(h) = instance(data, n, limit) {
                    best = Some(h);
                }
            }
            4 | BOX32 => {
                // closest child popped first
                let r = intersect_node(data, n, limit, o, d, inv, true);
                stack.extend(r.iter().rev().filter(|&&c| c != INVALID));
            }
            0..=3 => {
                // second triangle of a pair: tested as type 1, as the game's shader does
                if n & 7 == 0 && word(data, node_at(n) + 48) & 0x80 != 0 {
                    stack.push(n | 1);
                }
                let r = intersect_node(data, n, limit, o, d, inv, true).map(f32::from_bits);
                let t = r[0] / r[1];
                if r[0] != f32::INFINITY && t >= 0.0 && t < limit {
                    best = Some((t, word(data, node_at(n) + if n & 7 == 1 { 56 } else { 52 }), 0));
                }
            }
            _ => {}
        }
    }
    best
}

impl Bvh {
    /// Closest hit in a bottom level, as a shader's traversal loop finds it: (t, primitive).
    pub fn trace(&self, o: [f32; 3], d: [f32; 3], tmax: f32) -> Option<(f32, u32)> {
        closest(&self.data, self.root, o, d, tmax, &mut |_, _, _| None).map(|h| (h.0, h.1))
    }

    /// Closest hit through a top level as the game's shaders traverse it (instance node →
    /// ray to object space → bottom level found by address): (t, primitive, instance id).
    pub fn trace_scene<'b>(&self, blas: &dyn Fn(u64) -> Option<&'b [u8]>, o: [f32; 3], d: [f32; 3], tmax: f32) -> Option<(f32, u32, u32)> {
        closest(&self.data, self.root, o, d, tmax, &mut |data, n, limit| {
            let at = node_at(n);
            let (w48, w56, w60) = (word(data, at + 48), word(data, at + 56), word(data, at + 60));
            let f = |k: usize| f32::from_bits(word(data, at + 64 + 4 * k));
            let (o2, d2) = if w56 >> 31 != 0 {
                ([o[0] + f(0), o[1] + f(1), o[2] + f(2)], d)
            } else {
                let lin = |v: [f32; 3], r: usize| f(3 + 3 * r) * v[0] + f(4 + 3 * r) * v[1] + f(5 + 3 * r) * v[2];
                ([0, 1, 2].map(|r| lin(o, r) + f(r)), [0, 1, 2].map(|r| lin(d, r)))
            };
            let b = blas((w60 as u64) << 8)?;
            closest(b, w56 & 0x3FFF_FFFF, o2, d2, limit, &mut |_, _, _| None).map(|h| (h.0, h.1, w48 & 0xFF_FFFF))
        })
    }

    /// bounds of everything below the root
    pub fn bounds(&self) -> Aabb {
        if self.root == INVALID {
            return ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        }
        let at = node_at(self.root);
        let kids = (0..4).filter(|&k| word(&self.data, at + 4 * k) != INVALID);
        bounds(kids.flat_map(|k| [vec3(&self.data, at + 16 + 24 * k), vec3(&self.data, at + 28 + 24 * k)]))
    }
}

/// The tiles a walk reports what it reached in (`Reach::tiles`): a GPU view's (64 KiB)
pub const WALK_TILE: u64 = 0x1_0000;
/// node offsets and parent pointers further than this from a structure's base are not followed
const WALK_SPAN: u64 = 2 << 30;
/// tiles a walk keeps read under low host RAM (< 1 GiB available, or unknown): 64 MiB
pub const WALK_CACHE_LOW_RAM: usize = 1024;
/// tiles a walk keeps read when host RAM has >= 1 GiB available: 128 MiB
pub const WALK_CACHE_HIGH_RAM: usize = 2048;
/// host available physical RAM threshold (MiB) above which walk cache uses `WALK_CACHE_HIGH_RAM`
const WALK_CACHE_HIGH_RAM_MIN_AVAIL_MB: u64 = 1024;
/// root ids followed into one bottom level (besides its header's)
const WALK_ROOTS: usize = 8;

/// Peak live tile-buffer bytes held by any BVH walk cache across walks.
static WALK_CACHE_PEAK_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Choose bounded FIFO walk tile cache capacity based on host available physical RAM (MiB).
/// Fails closed to the conservative 64 MiB (`WALK_CACHE_LOW_RAM`) cap whenever `avail_mb` is
/// unavailable (`None`) or strictly below 1024 MiB (1 GiB).
pub const fn walk_cache_cap_for_avail_mb(avail_mb: Option<u64>) -> usize {
    match avail_mb {
        Some(mb) if mb >= WALK_CACHE_HIGH_RAM_MIN_AVAIL_MB => WALK_CACHE_HIGH_RAM,
        _ => WALK_CACHE_LOW_RAM,
    }
}

/// Peak live bytes held in the BVH walk tile cache across walks.
pub fn walk_cache_peak_bytes() -> u64 {
    WALK_CACHE_PEAK_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
pub fn reset_walk_cache_peak_for_test() {
    WALK_CACHE_PEAK_BYTES.store(0, std::sync::atomic::Ordering::Release);
}

#[inline]
fn record_walk_cache_peak(live_bytes: u64) {
    if live_bytes > WALK_CACHE_PEAK_BYTES.load(std::sync::atomic::Ordering::Relaxed) {
        WALK_CACHE_PEAK_BYTES.fetch_max(live_bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

/// How far a walk of the title's structures goes: it reads memory the title may be writing.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// nodes of one structure
    pub nodes: u64,
    /// nodes of a top level and its bottom levels
    pub scene_nodes: u64,
    /// bytes read in a walk (whole tiles)
    pub bytes: u64,
    /// distinct bottom levels of a top level
    pub bottoms: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { nodes: 4 << 20, scene_nodes: 32 << 20, bytes: 2 << 30, bottoms: 1 << 16 }
    }
}

/// Dense visited-bitset span: 4 MiB of 64-byte-aligned node offsets = 65,536 bits = 1,024 u64s (8 KiB).
const VISITED_DENSE_SPAN: u64 = 4 << 20;
const VISITED_DENSE_WORDS: usize = (VISITED_DENSE_SPAN / 64 / 64) as usize;
/// 4 KiB subpage granularity inside a 64 KiB `WALK_TILE` for negative unreadable-page caching.
const NEG_PAGE: u64 = 0x1000;
/// Relative node offset threshold (16 MiB) for 1-shot far-node diagnostic capture.
const FAR_NODE_DIAG_OFF: u64 = 16 << 20;
/// Maximum reusable 64 KiB tile buffers retained in thread-local `MemScratch` between walks (8 MiB).
pub const MEM_SCRATCH_MAX_BUFS: usize = 128;
/// Reduced scratch buffer cap under low host RAM (< 1 GiB available or unknown: 2 MiB).
const MEM_SCRATCH_LOW_RAM_BUFS: usize = 32;
/// Idle frame threshold after which thread-local `MemScratch` releases retained tile buffers.
const MEM_SCRATCH_IDLE_FRAMES: u64 = 60;

/// Diagnostic details of the first truncation / unreadable tile encountered during a BVH walk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkCut {
    pub level_va: u64,
    pub node: u32,
    pub h52: u32,
    pub h56: u32,
    pub missing_tile: u64,
    pub reason: &'static str,
    /// Header dword 0 (`hdr[0..4]`) of `level_va` (0 if header unreadable).
    pub hdr_w0: u32,
    /// Whether `is_compressed_header(&hdr)` (bit 24 of `hdr_w0`) was set.
    pub compressed_hdr: bool,
    /// Parent box node id that referenced `node` (0 if from header root or extra `roots`).
    pub parent_node: u32,
    /// The 4 child-id dwords of `parent_node` (all 0 if from header root or extra `roots`).
    pub parent_children: [u32; 4],
}

/// Result of attempting to read an aligned `WALK_TILE` (64 KiB) from title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileRead {
    /// Whole 64 KiB tile was copied into `out`.
    Whole,
    /// Whole 64 KiB tile could not be read; sub-ranges inside the tile may still be readable.
    Partial,
    /// Entire 64 KiB tile is known unreadable (e.g. unmapped `PAGE_NOACCESS` view tile);
    /// negative-cache the full tile in O(1) without sub-range probes.
    Unreadable,
}

/// Per-walk cache and readability counters for telemetry and shutdown summaries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkStats {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub neg_cache_hits: u64,
    pub unreadable_reads: u64,
}

/// What a traversal can read of one structure, found by walking it from its root(s).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reach {
    pub base: u64,
    /// nodes reached (box, triangle, instance)
    pub nodes: u64,
    /// [first, end) byte of the header and the nodes reached (whole nodes)
    pub span: (u64, u64),
    /// [first, end) byte of the parent pointers of the nodes reached; None: header @52 and @56
    /// are 0, no parent array
    pub parents: Option<(u64, u64)>,
    /// the `WALK_TILE` tiles of all of it, as (address, bytes) runs
    pub tiles: Vec<(u64, u64)>,
    /// the `WALK_TILE` tiles of unreadable header/node reads (`Err(false)`), as (address, bytes)
    /// runs; kept separate from `tiles` so `gpu_view_demand::ask` is never spammed while `Reg::watch`
    /// can still detect when those tiles later become populated.
    pub unreadable_tiles: Vec<(u64, u64)>,
    /// why the walk left something out
    pub cut: Option<&'static str>,
    /// details of the first truncation / unreadable tile encountered in this structure
    pub cut_info: Option<WalkCut>,
    /// 1-shot diagnostic snapshot for the first child/node at offset `>= 16 MiB` (even if readable)
    pub far_node_diag: Option<WalkCut>,
    /// 1-shot diagnostic snapshot for the first rejected compressed BLAS header
    pub compressed_reject: Option<CompressedHdrReject>,
}

/// A top level and the bottom levels its instance nodes reach (`walk_scene`).
#[derive(Debug, Default)]
pub struct Scene {
    pub top: Reach,
    /// the bottom levels walked (those `walk_scene`'s `walk` asked for), by address
    pub bottoms: Vec<Reach>,
    /// every distinct bottom-level address of an instance node reached, ascending
    pub referenced: Vec<u64>,
    /// the first thing any walk left out
    pub cut: Option<&'static str>,
    /// details of the first truncation / unreadable tile encountered across the scene
    pub cut_info: Option<WalkCut>,
    /// 1-shot diagnostic snapshot for the first child/node at offset `>= 16 MiB` across the scene
    pub far_node_diag: Option<WalkCut>,
    /// 1-shot diagnostic snapshot for the first rejected compressed BLAS header across the scene
    pub compressed_reject: Option<CompressedHdrReject>,
    /// per-walk cache hit/miss and negative-cache statistics
    pub stats: WalkStats,
}

/// Hybrid visited set: reusable 8 KiB dense bitset for 64B-aligned relative offsets `< 4 MiB`
/// (cleared only over touched words between structures, zero per-BLAS allocations), plus a sparse
/// `HashSet<u64>` fallback strictly for offsets `>= 4 MiB`.
struct Visited {
    dense: Box<[u64; VISITED_DENSE_WORDS]>,
    dense_touched_end: usize,
    overflow: std::collections::HashSet<u64>,
}

impl Visited {
    fn new() -> Self {
        let dense: Box<[u64; VISITED_DENSE_WORDS]> =
            vec![0u64; VISITED_DENSE_WORDS].into_boxed_slice().try_into().unwrap();
        Self {
            dense,
            dense_touched_end: 0,
            overflow: std::collections::HashSet::new(),
        }
    }

    fn clear(&mut self) {
        if self.dense_touched_end > 0 {
            self.dense[..self.dense_touched_end].fill(0);
            self.dense_touched_end = 0;
        }
        if !self.overflow.is_empty() {
            self.overflow.clear();
        }
    }

    #[inline]
    fn contains(&self, off: u64) -> bool {
        let k = off >> 6;
        if off < VISITED_DENSE_SPAN {
            let w = (k >> 6) as usize;
            let bit = 1u64 << (k & 63);
            w < self.dense_touched_end && (self.dense[w] & bit) != 0
        } else {
            self.overflow.contains(&k)
        }
    }

    #[inline]
    fn insert(&mut self, off: u64) -> bool {
        let k = off >> 6;
        if off < VISITED_DENSE_SPAN {
            let w = (k >> 6) as usize;
            let bit = 1u64 << (k & 63);
            if (self.dense[w] & bit) != 0 {
                return false;
            }
            self.dense[w] |= bit;
            if w + 1 > self.dense_touched_end {
                self.dense_touched_end = w + 1;
            }
            true
        } else {
            self.overflow.insert(k)
        }
    }
}

/// Reusable per-structure traversal buffers shared across every `walk()` call in a `walk_scene()`.
struct WalkBufs {
    visited: Visited,
    /// Offsets that failed readability in the current structure (kept separate from `visited` so
    /// unreadable nodes never poison `visited` while duplicate edges still terminate in O(1)).
    unreadable_seen: std::collections::HashSet<u64>,
    /// Traversal stack entries: `(node_id, parent_node_id, parent_children)`.
    stack: Vec<(u32, u32, [u32; 4])>,
}

impl WalkBufs {
    fn new() -> Self {
        Self {
            visited: Visited::new(),
            unreadable_seen: std::collections::HashSet::new(),
            stack: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.visited.clear();
        if !self.unreadable_seen.is_empty() {
            self.unreadable_seen.clear();
        }
        self.stack.clear();
    }

    fn shrink(&mut self) {
        self.clear();
        if self.visited.overflow.capacity() > 0 {
            self.visited.overflow.shrink_to_fit();
        }
        if self.unreadable_seen.capacity() > 0 {
            self.unreadable_seen.shrink_to_fit();
        }
        if self.stack.capacity() > 0 {
            self.stack.shrink_to_fit();
        }
    }
}

/// Reusable scratch state shared across BVH walks on a thread:
/// - reusable 8 KiB hybrid `Visited` bitset + stack (zero per-BLAS heap allocation),
/// - bounded pool of reusable 64 KiB tile buffers (avoids per-walk allocation / page-fault churn).
struct MemScratch {
    walk_bufs: WalkBufs,
    free_bufs: Vec<Box<[u8]>>,
    max_bufs: usize,
    last_used_frame: u64,
}

impl MemScratch {
    fn new() -> Self {
        Self::with_max_bufs(MEM_SCRATCH_MAX_BUFS)
    }

    fn with_max_bufs(max_bufs: usize) -> Self {
        Self {
            walk_bufs: WalkBufs::new(),
            free_bufs: Vec::new(),
            max_bufs,
            last_used_frame: 0,
        }
    }

    fn trim_if_idle(&mut self, now_frame: u64) {
        if now_frame.saturating_sub(self.last_used_frame) > MEM_SCRATCH_IDLE_FRAMES
            && (!self.free_bufs.is_empty()
                || self.walk_bufs.visited.overflow.capacity() > 0
                || self.walk_bufs.unreadable_seen.capacity() > 0
                || self.walk_bufs.stack.capacity() > 0)
        {
            self.free_bufs.clear();
            self.free_bufs.shrink_to_fit();
            self.walk_bufs.shrink();
        }
    }
}

fn effective_scratch_max_bufs_for(max_bufs: usize, avail_mb: Option<u64>) -> usize {
    match avail_mb {
        Some(mb) if mb >= WALK_CACHE_HIGH_RAM_MIN_AVAIL_MB => max_bufs,
        _ => max_bufs.min(MEM_SCRATCH_LOW_RAM_BUFS),
    }
}

static WALK_SCRATCH_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    static WALK_SCRATCH: std::cell::RefCell<MemScratch> = std::cell::RefCell::new(MemScratch::new());
}

/// Update the active BVH frame clock and release idle thread-local `MemScratch` tile buffers
/// when this thread has not walked any BVH for more than 60 frames.
pub fn trim_walk_scratch_if_idle(now_frame: u64) {
    WALK_SCRATCH_FRAME.fetch_max(now_frame, std::sync::atomic::Ordering::Relaxed);
    WALK_SCRATCH.with(|cell| {
        if let Ok(mut sc) = cell.try_borrow_mut() {
            sc.trim_if_idle(now_frame);
        }
    });
}

enum CachedTile {
    /// Whole 64 KiB tile read into a cached scratch buffer.
    Data(Box<[u8]>),
    /// Whole 64 KiB tile read failed; `bad_pages` is a 16-bit mask of 4 KiB subpages proven
    /// unreadable so repeated reads into those 4 KiB pages bail out in O(1).
    Partial { bad_pages: u16 },
    /// Entire 64 KiB tile is known unreadable: bail out in O(1) without probing `read`.
    Unreadable,
}

enum BufPool<'s> {
    Borrowed(&'s mut Vec<Box<[u8]>>, usize),
    #[cfg(test)]
    Owned(Vec<Box<[u8]>>, usize),
}

impl BufPool<'_> {
    #[inline]
    fn vec_and_max(&mut self) -> (&mut Vec<Box<[u8]>>, usize) {
        match self {
            Self::Borrowed(v, m) => (v, *m),
            #[cfg(test)]
            Self::Owned(v, m) => (v, *m),
        }
    }
}

/// The title's memory as a walk reads it: whole tiles in a bounded FIFO cache with reusable
/// 64 KiB scratch buffers and negative caching of unreadable 4 KiB / 64 KiB tiles.
struct Mem<'r, 't, 's> {
    read: &'r mut dyn FnMut(u64, &mut [u8]) -> bool,
    read_tile: Option<&'t mut dyn FnMut(u64, &mut [u8]) -> TileRead>,
    pool: BufPool<'s>,
    tiles: std::collections::HashMap<u64, CachedTile>,
    ring: std::collections::VecDeque<u64>,
    cache_cap: usize,
    live_tile_bufs: usize,
    bytes: u64,
    nodes: u64,
    lim: Limits,
    stats: WalkStats,
}

/// a read refused: `Err(true)` the byte cap, `Err(false)` memory that cannot be read
type Got = Result<(), bool>;

impl<'r, 't, 's> Mem<'r, 't, 's> {
    fn with_pool(
        read: &'r mut dyn FnMut(u64, &mut [u8]) -> bool,
        read_tile: Option<&'t mut dyn FnMut(u64, &mut [u8]) -> TileRead>,
        lim: Limits,
        cache_cap: usize,
        pool: BufPool<'s>,
    ) -> Self {
        Self {
            read,
            read_tile,
            pool,
            tiles: Default::default(),
            ring: Default::default(),
            cache_cap: cache_cap.max(1),
            live_tile_bufs: 0,
            bytes: 0,
            nodes: 0,
            lim,
            stats: WalkStats::default(),
        }
    }

    #[cfg(test)]
    fn with_cap(
        read: &'r mut dyn FnMut(u64, &mut [u8]) -> bool,
        lim: Limits,
        cache_cap: usize,
    ) -> Mem<'r, 'static, 'static> {
        Mem::with_pool(read, None, lim, cache_cap, BufPool::Owned(Vec::new(), MEM_SCRATCH_MAX_BUFS))
    }

    #[cfg(test)]
    fn new(read: &'r mut dyn FnMut(u64, &mut [u8]) -> bool, lim: Limits) -> Mem<'r, 'static, 'static> {
        let cap = walk_cache_cap_for_avail_mb(crate::ram_telemetry::cached_avail_phys_mb());
        Mem::with_cap(read, lim, cap)
    }

    #[inline]
    fn pop_free_buf(&mut self) -> Option<Box<[u8]>> {
        self.pool.vec_and_max().0.pop()
    }

    #[inline]
    fn push_free_buf(&mut self, buf: Box<[u8]>) {
        let (v, max_bufs) = self.pool.vec_and_max();
        if v.len() < max_bufs {
            v.push(buf);
        }
    }

    fn return_tiles_to_pool(&mut self) {
        let avail = crate::ram_telemetry::cached_avail_phys_mb();
        let (_, max_bufs) = self.pool.vec_and_max();
        let keep = effective_scratch_max_bufs_for(max_bufs, avail);
        for (_, entry) in self.tiles.drain() {
            if let CachedTile::Data(buf) = entry {
                let (v, _) = self.pool.vec_and_max();
                if v.len() < keep {
                    v.push(buf);
                }
            }
        }
        self.ring.clear();
        self.live_tile_bufs = 0;
        let (v, _) = self.pool.vec_and_max();
        if v.len() > keep {
            v.truncate(keep);
        }
    }

    fn get(&mut self, at: u64, out: &mut [u8]) -> Got {
        let end = at.checked_add(out.len() as u64).ok_or(false)?;
        let mut p = at;
        while p < end {
            let t = p & !(WALK_TILE - 1);
            let n = (end.min(t.saturating_add(WALK_TILE)) - p) as usize;
            let dst = &mut out[(p - at) as usize..][..n];
            let was_cached = self.tiles.contains_key(&t);
            if !was_cached {
                if self.bytes >= self.lim.bytes {
                    return Err(true);
                }
                self.stats.cache_misses = self.stats.cache_misses.saturating_add(1);
                let cap = self.cache_cap.max(1);
                let mut recycled = None;
                while self.tiles.len() >= cap {
                    if let Some(oldest) = self.ring.pop_front() {
                        if let Some(CachedTile::Data(buf)) = self.tiles.remove(&oldest) {
                            self.live_tile_bufs = self.live_tile_bufs.saturating_sub(1);
                            if recycled.is_none() {
                                recycled = Some(buf);
                            } else {
                                self.push_free_buf(buf);
                            }
                        }
                    } else {
                        self.return_tiles_to_pool();
                        break;
                    }
                }
                self.bytes += WALK_TILE;
                let mut b = recycled
                    .or_else(|| self.pop_free_buf())
                    .unwrap_or_else(|| vec![0u8; WALK_TILE as usize].into_boxed_slice());
                let tile_res = if t.checked_add(WALK_TILE).is_none() {
                    TileRead::Unreadable
                } else if let Some(rt) = self.read_tile.as_mut() {
                    rt(t, &mut b)
                } else if (self.read)(t, &mut b) {
                    TileRead::Whole
                } else {
                    TileRead::Partial
                };
                match tile_res {
                    TileRead::Whole => {
                        self.tiles.insert(t, CachedTile::Data(b));
                        self.live_tile_bufs += 1;
                        record_walk_cache_peak((self.live_tile_bufs as u64).saturating_mul(WALK_TILE));
                    }
                    TileRead::Partial => {
                        self.push_free_buf(b);
                        self.tiles.insert(t, CachedTile::Partial { bad_pages: 0 });
                    }
                    TileRead::Unreadable => {
                        self.push_free_buf(b);
                        self.tiles.insert(t, CachedTile::Unreadable);
                    }
                }
                self.ring.push_back(t);
            }
            match self.tiles.get_mut(&t) {
                Some(CachedTile::Data(b)) => {
                    if was_cached {
                        self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
                    }
                    dst.copy_from_slice(&b[(p - t) as usize..][..n]);
                }
                Some(CachedTile::Unreadable) => {
                    if was_cached {
                        self.stats.neg_cache_hits = self.stats.neg_cache_hits.saturating_add(1);
                    }
                    self.stats.unreadable_reads = self.stats.unreadable_reads.saturating_add(1);
                    return Err(false);
                }
                Some(slot @ CachedTile::Partial { .. }) => {
                    let CachedTile::Partial { bad_pages } = slot else { unreachable!() };
                    let first_pg = ((p - t) / NEG_PAGE) as usize;
                    let last_pg = ((p + n as u64 - 1 - t) / NEG_PAGE) as usize;
                    let page_mask = (((1u32 << (last_pg - first_pg + 1)) - 1) << first_pg) as u16;
                    if (*bad_pages & page_mask) != 0 {
                        self.stats.neg_cache_hits = self.stats.neg_cache_hits.saturating_add(1);
                        self.stats.unreadable_reads = self.stats.unreadable_reads.saturating_add(1);
                        return Err(false);
                    }
                    self.bytes += n as u64;
                    if !(self.read)(p, dst) {
                        self.stats.unreadable_reads = self.stats.unreadable_reads.saturating_add(1);
                        let mut promote = false;
                        if first_pg == last_pg {
                            let pg_start = t + (first_pg as u64) * NEG_PAGE;
                            let mut probe = [0u8; 1];
                            // Only negative-cache the 4 KiB subpage when its boundaries are also
                            // unreadable (protects sub-4KiB truncated slices while caching real
                            // uncommitted 4 KiB OS pages in O(1)).
                            let start_unreadable = p == pg_start
                                || (!(self.read)(pg_start, &mut probe)
                                    && !(self.read)(pg_start + NEG_PAGE - 1, &mut probe));
                            if start_unreadable {
                                *bad_pages |= 1u16 << first_pg;
                                promote = *bad_pages == u16::MAX;
                            }
                        }
                        if promote {
                            *slot = CachedTile::Unreadable;
                        }
                        return Err(false);
                    }
                }
                None => unreachable!(),
            }
            p += n as u64;
        }
        Ok(())
    }
}

impl Drop for Mem<'_, '_, '_> {
    fn drop(&mut self) {
        self.return_tiles_to_pool();
    }
}

/// `[at, at + len)`'s tiles onto `tiles` (indices)
fn touch(tiles: &mut Vec<u64>, at: u64, len: u64) {
    if len == 0 {
        return;
    }
    let Some(last_byte) = at.checked_add(len - 1) else {
        return;
    };
    for t in at / WALK_TILE..=last_byte / WALK_TILE {
        if tiles.last() != Some(&t) {
            tiles.push(t);
        }
    }
}

fn coalesce_tiles(mut tiles: Vec<u64>) -> Vec<(u64, u64)> {
    tiles.sort_unstable();
    tiles.dedup();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for t in tiles {
        match out.last_mut() {
            Some((a, n)) if *a + *n == t * WALK_TILE => *n += WALK_TILE,
            _ => out.push((t * WALK_TILE, WALK_TILE)),
        }
    }
    out
}

/// Every node the traversal can reach from the header's root and `roots`, once each (a visited
/// set: no loop, whatever the bytes say). `top`: box and instance nodes (whose (bottom-level
/// address, root) go to `found`); else box and triangle nodes.
fn walk(
    mem: &mut Mem<'_, '_, '_>,
    bufs: &mut WalkBufs,
    base: u64,
    roots: &[u32],
    top: bool,
    found: &mut Vec<(u64, u32)>,
) -> Reach {
    let mut r = Reach { base, span: (base, base), ..Default::default() };
    let mut hdr = [0u8; HEADER_BYTES];
    let mut unreadable = Vec::new();
    let note_cut = |r: &mut Reach,
                    reason: &'static str,
                    node: u32,
                    h52: u32,
                    h56: u32,
                    missing_tile: u64,
                    hdr_w0: u32,
                    compressed_hdr: bool,
                    parent_node: u32,
                    parent_children: [u32; 4],
                    force: bool| {
        if force || r.cut.is_none() {
            r.cut = Some(reason);
        }
        if r.cut_info.is_none() {
            r.cut_info = Some(WalkCut {
                level_va: base,
                node,
                h52,
                h56,
                missing_tile,
                reason,
                hdr_w0,
                compressed_hdr,
                parent_node,
                parent_children,
            });
        }
    };
    if base.checked_add(WALK_SPAN).is_none() {
        note_cut(&mut r, "header unreadable", 0, 0, 0, base & !(WALK_TILE - 1), 0, false, 0, [0; 4], true);
        return r;
    }
    match mem.get(base, &mut hdr[..COMPACT_HEADER_BYTES]) {
        Ok(()) => {}
        Err(true) => {
            note_cut(&mut r, "byte cap", 0, 0, 0, base & !(WALK_TILE - 1), 0, false, 0, [0; 4], true);
            return r;
        }
        Err(false) => {
            touch(&mut unreadable, base, HEADER_BYTES as u64);
            r.unreadable_tiles = coalesce_tiles(unreadable);
            note_cut(&mut r, "header unreadable", 0, 0, 0, base & !(WALK_TILE - 1), 0, false, 0, [0; 4], true);
            return r;
        }
    }
    let (h52, h56) = (word(&hdr, 52), word(&hdr, 56));
    if !top && is_compressed_header(&hdr) {
        let hdr_w0 = word(&hdr, 0);
        let root = word(&hdr, ROOT_AT);
        match compressed_blas_bytes_checked(&hdr) {
            Ok(total_bytes) => {
                let mut tiles = Vec::new();
                let first_tile = base & !(WALK_TILE - 1);
                let end = base + total_bytes;
                let last_tile = (end - 1) & !(WALK_TILE - 1);
                let mut tile = first_tile;
                let mut probe = [0u8; 1];
                while tile <= last_tile {
                    let probe_at = tile.max(base);
                    match mem.get(probe_at, &mut probe) {
                        Ok(()) => {
                            touch(&mut tiles, tile, WALK_TILE);
                        }
                        Err(true) => {
                            note_cut(
                                &mut r,
                                "byte cap",
                                root,
                                h52,
                                h56,
                                tile,
                                hdr_w0,
                                true,
                                0,
                                [0; 4],
                                true,
                            );
                            break;
                        }
                        Err(false) => {
                            touch(&mut unreadable, tile, WALK_TILE);
                            note_cut(
                                &mut r,
                                "node unreadable",
                                root,
                                h52,
                                h56,
                                tile,
                                hdr_w0,
                                true,
                                0,
                                [0; 4],
                                false,
                            );
                        }
                    }
                    let Some(next) = tile.checked_add(WALK_TILE) else {
                        break;
                    };
                    tile = next;
                }
                r.nodes = (word(&hdr, 4) as u64).max(1);
                mem.nodes += 1;
                r.span = (base, end);
                r.parents = (h52 > COMPRESSED_HEADER_BYTES as u32).then_some((
                    base + COMPRESSED_HEADER_BYTES as u64,
                    base + h52 as u64,
                ));
                r.tiles = coalesce_tiles(tiles);
                r.unreadable_tiles = coalesce_tiles(unreadable);
                return r;
            }
            Err(reject_reason) => {
                // Never feed a dehydrated/compressed header that failed structural validation
                // into the uncompressed child walker: compressed payload markers (e.g.
                // `0x04000000`) decode as bogus +512 MiB child offsets. Report an explicit cut
                // bounded to the header tile and capture the header words for diagnostics.
                let mut tiles = Vec::new();
                touch(&mut tiles, base, 64);
                r.span = (base, base + 64);
                r.tiles = coalesce_tiles(tiles);
                r.compressed_reject = Some(CompressedHdrReject {
                    level_va: base,
                    reject_reason,
                    w0: hdr_w0,
                    w4: word(&hdr, 4),
                    w12: word(&hdr, 12),
                    w40: word(&hdr, 40),
                    w48: root,
                    w52: h52,
                    w56: h56,
                });
                note_cut(
                    &mut r,
                    "compressed header rejected",
                    root,
                    h52,
                    h56,
                    base & !(WALK_TILE - 1),
                    hdr_w0,
                    true,
                    0,
                    [0; 4],
                    true,
                );
                return r;
            }
        }
    }
    let hdr_w0 = word(&hdr, 0);
    // Uncompressed v6 BLASes (`0x80000006` / `0x80020006`) use a 64-byte header followed by a
    // parent table `[64..h52)` and 64-byte leaves starting at `h52`. Small BLASes can have
    // `h52` in `64..256` (e.g. `0x80` or `0xc0`), so their first leaf sits below `HEADER_BYTES`
    // (256) and must not be cut as `bad node id`.
    let small_v6_blas = !top
        && (hdr_w0 & 0x8100_FFFF) == 0x8000_0006
        && (COMPACT_HEADER_BYTES as u32..HEADER_BYTES as u32).contains(&h52)
        && h52 % 64 == 0;
    let want_hdr_bytes = if h52 == COMPACT_HEADER_BYTES as u32 {
        COMPACT_HEADER_BYTES
    } else if small_v6_blas {
        h52 as usize
    } else {
        HEADER_BYTES
    };
    let hdr_bytes = if want_hdr_bytes == COMPACT_HEADER_BYTES {
        COMPACT_HEADER_BYTES as u64
    } else {
        match mem.get(base + COMPACT_HEADER_BYTES as u64, &mut hdr[COMPACT_HEADER_BYTES..want_hdr_bytes]) {
            Ok(()) => want_hdr_bytes as u64,
            Err(true) => {
                note_cut(&mut r, "byte cap", 0, 0, 0, base & !(WALK_TILE - 1), 0, false, 0, [0; 4], true);
                return r;
            }
            Err(false) => {
                touch(&mut unreadable, base, want_hdr_bytes as u64);
                r.unreadable_tiles = coalesce_tiles(unreadable);
                note_cut(&mut r, "header unreadable", 0, 0, 0, base & !(WALK_TILE - 1), 0, false, 0, [0; 4], true);
                return r;
            }
        }
    };
    let compressed_hdr = is_compressed_header(&hdr);
    // the parent of node n at base + 4·(n / 64 − shift); h56 is a signed i32 byte offset
    // (negative when the parent-pointer table precedes `base`, e.g. in the previous 64 KiB tile).
    let mut tiles = Vec::new();
    touch(&mut tiles, base, hdr_bytes);
    r.span.1 = base + hdr_bytes;
    let shift = (h52 != 0 || h56 != 0).then(|| (h52 >> 6) as i64 - ((h56 as i32) >> 2) as i64);
    let mut parents: Option<(u64, u64)> = None;
    bufs.clear();
    bufs.stack.push((word(&hdr, ROOT_AT), 0, [0; 4]));
    for &root in roots.iter().rev() {
        bufs.stack.push((root, 0, [0; 4]));
    }
    let mut node = [0u8; 128];
    while let Some((n, parent_node, parent_children)) = bufs.stack.pop() {
        if n == INVALID {
            continue;
        }
        let ty = n & 7;
        let (size, kind) = match ty {
            BOX32 => (128, true),
            4 => (64, true),
            INSTANCE => (128, top),
            0..=3 | 7 => (64, !top),
            _ => (0, false),
        };
        let off = node_at(n) as u64;
        if !kind || off < hdr_bytes || off + size > WALK_SPAN {
            note_cut(&mut r, "bad node id", n, h52, h56, 0, hdr_w0, compressed_hdr, parent_node, parent_children, false);
            continue;
        }
        if bufs.visited.contains(off) || bufs.unreadable_seen.contains(&off) {
            continue;
        }
        if r.nodes >= mem.lim.nodes || mem.nodes >= mem.lim.scene_nodes {
            note_cut(
                &mut r,
                "node cap",
                n,
                h52,
                h56,
                (base + off) & !(WALK_TILE - 1),
                hdr_w0,
                compressed_hdr,
                parent_node,
                parent_children,
                true,
            );
            break;
        }
        let at = base + off;
        if off >= FAR_NODE_DIAG_OFF && r.far_node_diag.is_none() {
            r.far_node_diag = Some(WalkCut {
                level_va: base,
                node: n,
                h52,
                h56,
                missing_tile: at & !(WALK_TILE - 1),
                reason: "far node >=16MiB",
                hdr_w0,
                compressed_hdr,
                parent_node,
                parent_children,
            });
        }
        // Check readability BEFORE inserting into `visited` so an unreadable/unmapped node
        // never poisons `visited` or allocates dense bitset pages for bogus far offsets.
        let b = &mut node[..size as usize];
        match mem.get(at, b) {
            Ok(()) => {
                bufs.visited.insert(off);
            }
            Err(true) => {
                note_cut(
                    &mut r,
                    "byte cap",
                    n,
                    h52,
                    h56,
                    at & !(WALK_TILE - 1),
                    hdr_w0,
                    compressed_hdr,
                    parent_node,
                    parent_children,
                    true,
                );
                break;
            }
            Err(false) => {
                bufs.unreadable_seen.insert(off);
                touch(&mut unreadable, at, size);
                note_cut(
                    &mut r,
                    "node unreadable",
                    n,
                    h52,
                    h56,
                    at & !(WALK_TILE - 1),
                    hdr_w0,
                    compressed_hdr,
                    parent_node,
                    parent_children,
                    false,
                );
                continue;
            }
        }
        let b: &[u8] = b;
        r.nodes += 1;
        mem.nodes += 1;
        r.span = (r.span.0.min(at), r.span.1.max(at + size));
        touch(&mut tiles, at, size);
        if let Some(s) = shift {
            let d = 4 * ((off / 64) as i64 - s);
            // Static (non-updatable) BLASes encode `h56 = 0x40 - num_leaves * 4 < 0` so box
            // nodes map into `[base + 0x40 .. base + h52)` while leaf nodes have no parent
            // pointer entry (otherwise `d < 64` falsely touches the preceding 64 KiB tile).
            let touch_parent = top || (h56 as i32) >= 0 || ty == BOX32 || ty == 4 || d >= 64;
            if touch_parent {
                match base.checked_add_signed(d).filter(|_| d.unsigned_abs() <= WALK_SPAN) {
                    Some(p) => {
                        parents = Some(parents.map_or((p, p + 4), |(lo, hi)| (lo.min(p), hi.max(p + 4))));
                        touch(&mut tiles, p, 4);
                    }
                    None => note_cut(
                        &mut r,
                        "parent pointer out of range",
                        n,
                        h52,
                        h56,
                        0,
                        hdr_w0,
                        compressed_hdr,
                        parent_node,
                        parent_children,
                        false,
                    ),
                }
            }
        }
        match ty {
            BOX32 | 4 => {
                let kids = [word(b, 0), word(b, 4), word(b, 8), word(b, 12)];
                for &c in kids.iter().rev() {
                    if c != INVALID && c != 0 {
                        bufs.stack.push((c, n, kids));
                    }
                }
            }
            INSTANCE => {
                let (root, addr) = (word(b, 56) & 0x3FFF_FFFF, (word(b, 60) as u64) << 8);
                if addr != 0 && root != 0x3FFF_FFFF {
                    found.push((addr, root));
                }
            }
            _ => {}
        }
    }
    r.parents = parents;
    r.tiles = coalesce_tiles(tiles);
    r.unreadable_tiles = coalesce_tiles(unreadable);
    r
}

fn walk_scene_with_scratch(
    read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
    read_tile: Option<&mut dyn FnMut(u64, &mut [u8]) -> TileRead>,
    base: u64,
    lim: &Limits,
    walk_bottom: &mut dyn FnMut(u64) -> bool,
    scratch: &mut MemScratch,
) -> Scene {
    scratch.last_used_frame = WALK_SCRATCH_FRAME.load(std::sync::atomic::Ordering::Relaxed);
    let cap = walk_cache_cap_for_avail_mb(crate::ram_telemetry::cached_avail_phys_mb());
    let MemScratch { walk_bufs, free_bufs, max_bufs, .. } = scratch;
    let mut mem = Mem::with_pool(read, read_tile, *lim, cap, BufPool::Borrowed(free_bufs, *max_bufs));
    let mut found = Vec::new();
    let top = walk(&mut mem, walk_bufs, base, &[], true, &mut found);
    let mut s = Scene {
        cut: top.cut,
        cut_info: top.cut_info,
        far_node_diag: top.far_node_diag,
        compressed_reject: top.compressed_reject,
        top,
        ..Default::default()
    };
    found.sort_unstable();
    found.dedup();
    let mut dummy_found = Vec::new();
    for g in found.chunk_by(|a, b| a.0 == b.0) {
        if s.referenced.len() >= lim.bottoms {
            s.cut = s.cut.or(Some("bottom-level cap"));
            s.cut_info = s.cut_info.or(Some(WalkCut {
                level_va: base,
                node: 0,
                h52: 0,
                h56: 0,
                missing_tile: g[0].0 & !(WALK_TILE - 1),
                reason: "bottom-level cap",
                ..Default::default()
            }));
            break;
        }
        let addr = g[0].0;
        s.referenced.push(addr);
        if !walk_bottom(addr) {
            continue;
        }
        let roots: Vec<u32> = g.iter().take(WALK_ROOTS).map(|x| x.1).collect();
        dummy_found.clear();
        let b = walk(&mut mem, walk_bufs, addr, &roots, false, &mut dummy_found);
        s.cut = s.cut.or(b.cut);
        s.cut_info = s.cut_info.or(b.cut_info);
        s.far_node_diag = s.far_node_diag.or(b.far_node_diag);
        s.compressed_reject = s.compressed_reject.or(b.compressed_reject);
        s.bottoms.push(b);
    }
    s.stats = mem.stats;
    s
}

/// What a ray traversal can read of the top level at `base` and of the bottom levels its
/// instance nodes reach, through `read` (copies `out.len()` bytes at an address; false when any
/// of them cannot be read). A bottom level is walked when `walk_bottom(address)` says so (one
/// known already need not be). Never more than `lim`; what was left out is in the `cut`s.
pub fn walk_scene(read: &mut dyn FnMut(u64, &mut [u8]) -> bool, base: u64, lim: &Limits, walk_bottom: &mut dyn FnMut(u64) -> bool) -> Scene {
    WALK_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut sc) => walk_scene_with_scratch(read, None, base, lim, walk_bottom, &mut sc),
        Err(_) => {
            let mut tmp = MemScratch::new();
            walk_scene_with_scratch(read, None, base, lim, walk_bottom, &mut tmp)
        }
    })
}

/// Like [`walk_scene`], with a dedicated aligned 64 KiB `read_tile` fast path that can return
/// [`TileRead::Unreadable`] to negative-cache whole unmapped view tiles in O(1).
pub fn walk_scene_tiled(
    read_tile: &mut dyn FnMut(u64, &mut [u8]) -> TileRead,
    read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
    base: u64,
    lim: &Limits,
    walk_bottom: &mut dyn FnMut(u64) -> bool,
) -> Scene {
    WALK_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut sc) => walk_scene_with_scratch(read, Some(read_tile), base, lim, walk_bottom, &mut sc),
        Err(_) => {
            let mut tmp = MemScratch::new();
            walk_scene_with_scratch(read, Some(read_tile), base, lim, walk_bottom, &mut tmp)
        }
    })
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod walk_hardening_tests {
    #![cfg(feature = "t-core-host")]
    use super::*;

    fn read_regions(regions: &[(u64, Vec<u8>)]) -> impl FnMut(u64, &mut [u8]) -> bool + '_ {
        move |a, out| {
            let r = regions.iter().find(|(at, d)| a >= *at && a + out.len() as u64 <= at + d.len() as u64);
            r.map(|(at, d)| out.copy_from_slice(&d[(a - at) as usize..][..out.len()])).is_some()
        }
    }

    #[test]
    fn box32_and_box16_zero_child_slots_are_skipped_without_bad_node_id_cut() {
        const TOP_VA: u64 = 0x20_0000_0000;
        const BLAS_VA: u64 = 0x10_0000_0000;

        // BLAS with BOX32 root having `[tri_child, 0, INVALID, 0]`: zero child slots must be
        // skipped cleanly (matching `intersect_node`) without tripping `"bad node id"`.
        let mut blas_box32 = vec![0u8; WALK_TILE as usize];
        let blas_root32 = (HEADER_BYTES / 8) as u32 | BOX32;
        let tri_off = HEADER_BYTES + BOX_BYTES;
        let tri_id = (tri_off / 8) as u32;
        put(&mut blas_box32, ROOT_AT, &[blas_root32]);
        put(&mut blas_box32, HEADER_BYTES, &[tri_id, 0, INVALID, 0]);
        put(&mut blas_box32, tri_off + 48, &[1, 0, INVALID, 0x89]);

        // TLAS with BOX32 root having `[inst_child, 0, 0, INVALID]`.
        let mut tlas = vec![0u8; WALK_TILE as usize];
        let top_root = (HEADER_BYTES / 8) as u32 | BOX32;
        let inst_off = HEADER_BYTES + BOX_BYTES;
        let inst_id = (inst_off / 8) as u32 | INSTANCE;
        put(&mut tlas, ROOT_AT, &[top_root]);
        put(&mut tlas, HEADER_BYTES, &[inst_id, 0, 0, INVALID]);
        put(&mut tlas, inst_off + 56, &[blas_root32, (BLAS_VA >> 8) as u32]);

        let regions = vec![(TOP_VA, tlas.clone()), (BLAS_VA, blas_box32)];
        let s = walk_scene(&mut read_regions(&regions), TOP_VA, &Limits::default(), &mut |_| true);
        assert_eq!(s.cut, None, "unused 0 child slots in BOX32 must not trigger bad node id");
        assert_eq!(s.top.nodes, 2);
        assert_eq!(s.referenced, vec![BLAS_VA]);
        assert_eq!(s.bottoms.len(), 1);
        assert_eq!(s.bottoms[0].nodes, 2);
        assert_eq!(s.bottoms[0].cut, None);

        // BOX16 (type 4) root with `[0, tri_child, 0, INVALID]` also skips 0 cleanly.
        let mut blas_box16 = vec![0u8; WALK_TILE as usize];
        let blas_root16 = (HEADER_BYTES / 8) as u32 | 4;
        let tri16_off = HEADER_BYTES + 64;
        let tri16_id = (tri16_off / 8) as u32;
        put(&mut blas_box16, ROOT_AT, &[blas_root16]);
        put(&mut blas_box16, HEADER_BYTES, &[0, tri16_id, 0, INVALID]);
        put(&mut blas_box16, tri16_off + 48, &[1, 0, INVALID, 0x89]);
        put(&mut tlas, inst_off + 56, &[blas_root16, (BLAS_VA >> 8) as u32]);

        let regions16 = vec![(TOP_VA, tlas), (BLAS_VA, blas_box16)];
        let s16 = walk_scene(&mut read_regions(&regions16), TOP_VA, &Limits::default(), &mut |_| true);
        assert_eq!(s16.cut, None, "unused 0 child slots in BOX16 must not trigger bad node id");
        assert_eq!(s16.bottoms[0].nodes, 2);

        // An all-zero header root (`ROOT_AT == 0`) must STILL report `"bad node id"` with node 0
        // so `bvh_tile_demand::is_uninitialized_zero_header` keeps detecting uninitialized headers.
        let zero_tlas = vec![0u8; WALK_TILE as usize];
        let zero_regions = vec![(TOP_VA, zero_tlas)];
        let sz = walk_scene(&mut read_regions(&zero_regions), TOP_VA, &Limits::default(), &mut |_| true);
        assert_eq!(sz.top.nodes, 0);
        assert_eq!(sz.top.cut, Some("bad node id"));
        assert_eq!(sz.top.cut_info.map(|c| c.node), Some(0));
    }

    #[test]
    fn procedural_leaf_type_7_is_walked_in_bottom_level_and_rejected_in_top_level() {
        const TOP_VA: u64 = 0x22_0000_0000;
        const BLAS_VA: u64 = 0x12_0000_0000;

        let mut blas = vec![0u8; WALK_TILE as usize];
        let blas_root = (HEADER_BYTES / 8) as u32 | BOX32;
        let proc_off = HEADER_BYTES + BOX_BYTES;
        let proc_id = (proc_off / 8) as u32 | 7;
        put(&mut blas, ROOT_AT, &[blas_root]);
        put(&mut blas, HEADER_BYTES, &[proc_id, INVALID, INVALID, INVALID]);

        let mut tlas = vec![0u8; WALK_TILE as usize];
        let top_root = (HEADER_BYTES / 8) as u32 | BOX32;
        let inst_off = HEADER_BYTES + BOX_BYTES;
        let inst_id = (inst_off / 8) as u32 | INSTANCE;
        put(&mut tlas, ROOT_AT, &[top_root]);
        put(&mut tlas, HEADER_BYTES, &[inst_id, INVALID, INVALID, INVALID]);
        put(&mut tlas, inst_off + 56, &[blas_root, (BLAS_VA >> 8) as u32]);

        let regions = vec![(TOP_VA, tlas), (BLAS_VA, blas)];
        let s = walk_scene(&mut read_regions(&regions), TOP_VA, &Limits::default(), &mut |_| true);
        assert_eq!(s.cut, None, "procedural leaf type 7 in BLAS must walk cleanly");
        assert_eq!(s.bottoms[0].nodes, 2);

        // Type 7 on a top-level BVH remains invalid (`"bad node id"`).
        let mut bad_top = vec![0u8; WALK_TILE as usize];
        put(&mut bad_top, ROOT_AT, &[((HEADER_BYTES / 8) as u32) | 7]);
        let bad_regions = vec![(TOP_VA, bad_top)];
        let sb = walk_scene(&mut read_regions(&bad_regions), TOP_VA, &Limits::default(), &mut |_| true);
        assert_eq!((sb.top.nodes, sb.top.cut), (0, Some("bad node id")));
    }

    #[test]
    fn walk_cache_evicts_oldest_tile_fifo_without_cliff_clearing_recent_tiles() {
        const T0: u64 = 0x10_0000;
        const T1: u64 = T0 + WALK_TILE;
        const T2: u64 = T0 + 2 * WALK_TILE;

        let read_counts = [
            std::cell::Cell::new(0usize),
            std::cell::Cell::new(0),
            std::cell::Cell::new(0),
        ];
        let counts = || [read_counts[0].get(), read_counts[1].get(), read_counts[2].get()];
        let mut reader = |a: u64, out: &mut [u8]| {
            let idx = match a {
                T0 => 0,
                T1 => 1,
                T2 => 2,
                _ => return false,
            };
            read_counts[idx].set(read_counts[idx].get() + 1);
            out.fill((idx + 1) as u8);
            true
        };
        let mut mem = Mem::with_cap(&mut reader, Limits::default(), 2);
        let mut buf = [0u8; 4];

        assert_eq!(mem.get(T0, &mut buf), Ok(()));
        assert_eq!(buf, [1; 4]);
        assert_eq!(mem.get(T1, &mut buf), Ok(()));
        assert_eq!(buf, [2; 4]);
        // 3rd tile evicts ONLY T0 (keeps T1 hot in cache instead of cliff-clearing!).
        assert_eq!(mem.get(T2, &mut buf), Ok(()));
        assert_eq!(buf, [3; 4]);
        assert_eq!(mem.tiles.len(), 2);
        assert_eq!(mem.ring.len(), 2);
        assert_eq!(mem.live_tile_bufs, 2);

        // Re-reading T1 and T2 must hit cache (zero extra reads).
        assert_eq!(mem.get(T1 + 64, &mut buf), Ok(()));
        assert_eq!(buf, [2; 4]);
        assert_eq!(mem.get(T2 + 64, &mut buf), Ok(()));
        assert_eq!(buf, [3; 4]);
        assert_eq!(counts(), [1, 1, 1], "FIFO eviction must keep recent T1 and T2 cached");

        // Re-reading evicted T0 re-fetches T0 and evicts T1, keeping T2 hot.
        assert_eq!(mem.get(T0 + 64, &mut buf), Ok(()));
        assert_eq!(buf, [1; 4]);
        assert_eq!(mem.get(T2 + 128, &mut buf), Ok(()));
        assert_eq!(buf, [3; 4]);
        assert_eq!(counts(), [2, 1, 1]);
    }

    #[test]
    fn walk_cache_cap_adapts_to_avail_ram_and_fails_closed_below_1gib() {
        assert_eq!(WALK_CACHE_LOW_RAM, 1024);
        assert_eq!(WALK_CACHE_HIGH_RAM, 2048);
        assert_eq!(walk_cache_cap_for_avail_mb(None), WALK_CACHE_LOW_RAM);
        assert_eq!(walk_cache_cap_for_avail_mb(Some(0)), WALK_CACHE_LOW_RAM);
        assert_eq!(walk_cache_cap_for_avail_mb(Some(512)), WALK_CACHE_LOW_RAM);
        assert_eq!(walk_cache_cap_for_avail_mb(Some(1023)), WALK_CACHE_LOW_RAM);
        assert_eq!(walk_cache_cap_for_avail_mb(Some(1024)), WALK_CACHE_HIGH_RAM);
        assert_eq!(walk_cache_cap_for_avail_mb(Some(4096)), WALK_CACHE_HIGH_RAM);
        assert_eq!(walk_cache_cap_for_avail_mb(Some(u64::MAX)), WALK_CACHE_HIGH_RAM);
    }

    #[test]
    fn walk_cache_peak_bytes_tracks_live_tile_high_watermark() {
        const BASE: u64 = 0x40_0000;
        const CAP_LARGE: usize = 12;
        const CAP_SMALL: usize = 3;

        reset_walk_cache_peak_for_test();

        let mut reader = |a: u64, out: &mut [u8]| {
            if a >= BASE && a < BASE + 20 * WALK_TILE {
                let idx = ((a - BASE) / WALK_TILE) as u8;
                out.fill(idx.wrapping_add(1));
                true
            } else {
                false
            }
        };

        let mut buf = [0u8; 4];
        {
            let mut mem = Mem::with_cap(&mut reader, Limits::default(), CAP_LARGE);
            for i in 0..20u64 {
                assert_eq!(mem.get(BASE + i * WALK_TILE, &mut buf), Ok(()));
                assert_eq!(buf, [(i as u8).wrapping_add(1); 4]);
                assert!(mem.live_tile_bufs <= CAP_LARGE);
            }
            assert_eq!(mem.tiles.len(), CAP_LARGE);
            assert_eq!(mem.live_tile_bufs, CAP_LARGE);
        }
        let peak_after_large = walk_cache_peak_bytes();
        assert!(
            peak_after_large >= (CAP_LARGE as u64) * WALK_TILE,
            "peak bytes ({peak_after_large}) must reflect at least {CAP_LARGE} live tiles"
        );

        // Subsequent smaller walk must stay capped and never reduce the monotonic peak high-watermark.
        {
            let mut mem_small = Mem::with_cap(&mut reader, Limits::default(), CAP_SMALL);
            for i in 0..6u64 {
                assert_eq!(mem_small.get(BASE + i * WALK_TILE, &mut buf), Ok(()));
            }
            assert_eq!(mem_small.tiles.len(), CAP_SMALL);
            assert_eq!(mem_small.live_tile_bufs, CAP_SMALL);
        }
        assert!(
            walk_cache_peak_bytes() >= peak_after_large,
            "walk_cache_peak_bytes must remain a monotonic high-watermark across walks"
        );

        // `Mem::new` selects one of the two adaptive caps based on cached host available RAM.
        let mem_auto = Mem::new(&mut reader, Limits::default());
        assert!(
            mem_auto.cache_cap == WALK_CACHE_LOW_RAM || mem_auto.cache_cap == WALK_CACHE_HIGH_RAM,
            "unexpected adaptive cache_cap: {}",
            mem_auto.cache_cap
        );
    }

    #[test]
    fn hybrid_visited_uses_8kib_dense_below_4mib_and_overflow_above_4mib() {
        let mut v = Visited::new();
        assert_eq!(std::mem::size_of_val(&*v.dense), 8192);
        assert_eq!(v.dense_touched_end, 0);
        assert!(v.overflow.is_empty());

        let near_a = HEADER_BYTES as u64;
        let near_b = VISITED_DENSE_SPAN - 64;
        assert!(v.insert(near_a));
        assert!(!v.insert(near_a));
        assert!(v.insert(near_b));
        assert!(!v.insert(near_b));
        assert!(v.contains(near_a) && v.contains(near_b));
        assert!(v.overflow.is_empty(), "< 4 MiB offsets must stay strictly in the 8 KiB dense bitset");
        assert_eq!(v.dense_touched_end, VISITED_DENSE_WORDS);

        // Offsets >= 4 MiB (e.g. 4 MiB boundary and 512 MiB far child) go to sparse overflow.
        let far_a = VISITED_DENSE_SPAN;
        let far_b = 0x2000_0000u64;
        assert!(v.insert(far_a));
        assert!(!v.insert(far_a));
        assert!(v.insert(far_b));
        assert!(!v.insert(far_b));
        assert!(v.contains(far_a) && v.contains(far_b));
        assert_eq!(v.overflow.len(), 2);

        // Clear resets only touched dense words and overflow cleanly.
        v.clear();
        assert_eq!(v.dense_touched_end, 0);
        assert!(v.overflow.is_empty());
        assert!(!v.contains(near_a) && !v.contains(near_b) && !v.contains(far_a) && !v.contains(far_b));

        // Subsequent small structure touches only word 0.
        assert!(v.insert(HEADER_BYTES as u64));
        assert_eq!(v.dense_touched_end, 1);
    }

    #[test]
    fn unreadable_node_does_not_poison_visited_and_deduplicates_duplicate_edges() {
        const BLAS_VA: u64 = 0x14_0000_0000;
        let mut blas0 = vec![0u8; WALK_TILE as usize];
        let root = (HEADER_BYTES / 8) as u32 | BOX32;
        let near_unreadable_id = (WALK_TILE / 8) as u32; // offset 64 KiB (< 4 MiB)
        let far_unreadable_id = (0x2000_0000u64 / 8) as u32; // offset 512 MiB (>= 4 MiB)
        put(&mut blas0, ROOT_AT, &[root]);
        // Duplicate edges to both near and far unreadable children.
        put(
            &mut blas0,
            HEADER_BYTES,
            &[near_unreadable_id, near_unreadable_id, far_unreadable_id, far_unreadable_id],
        );

        let far_probes = std::cell::Cell::new(0usize);
        let mut reader = |a: u64, out: &mut [u8]| {
            if a >= BLAS_VA + 0x2000_0000 {
                far_probes.set(far_probes.get() + 1);
            }
            if a >= BLAS_VA && a + out.len() as u64 <= BLAS_VA + blas0.len() as u64 {
                out.copy_from_slice(&blas0[(a - BLAS_VA) as usize..][..out.len()]);
                true
            } else {
                false
            }
        };
        let mut bufs = WalkBufs::new();
        let mut mem = Mem::with_cap(&mut reader, Limits::default(), 16);
        let r = walk(&mut mem, &mut bufs, BLAS_VA, &[], false, &mut Vec::new());

        assert_eq!(r.nodes, 1, "only readable root box counted");
        assert_eq!(r.cut, Some("node unreadable"));
        // Readable root is in `visited`; unreadable near/far nodes MUST NOT poison `visited`.
        assert!(bufs.visited.contains(HEADER_BYTES as u64));
        assert!(!bufs.visited.contains(WALK_TILE), "unreadable near node must not enter visited");
        assert!(!bufs.visited.contains(0x2000_0000), "unreadable far node must not enter visited");
        assert!(bufs.visited.overflow.is_empty(), "unreadable far node must not grow visited.overflow");
        assert!(bufs.unreadable_seen.contains(&WALK_TILE));
        assert!(bufs.unreadable_seen.contains(&0x2000_0000));
        // Duplicate edge to the same far node was deduplicated after the first tile+node miss.
        assert!(far_probes.get() <= 2, "duplicate unreadable far child must not re-probe repeatedly: {}", far_probes.get());
    }

    #[test]
    fn negative_tile_cache_bails_out_in_o1_for_unreadable_4kib_pages_and_64kib_tiles() {
        const T_PARTIAL: u64 = 0x50_0000;
        const T_UNREAD: u64 = 0x60_0000;

        // Part A: 4 KiB negative cache inside a partially-readable 64 KiB tile.
        // Page 0 (0x0000..0x1000) and Page 2 (0x2000..0x3000) are readable; Page 1 (0x1000..0x2000) is not.
        let page1_calls = std::cell::Cell::new(0usize);
        let mut partial_reader = |a: u64, out: &mut [u8]| {
            let end = a + out.len() as u64;
            if a >= T_PARTIAL + NEG_PAGE && a < T_PARTIAL + 2 * NEG_PAGE {
                page1_calls.set(page1_calls.get() + 1);
            }
            if (a >= T_PARTIAL && end <= T_PARTIAL + NEG_PAGE)
                || (a >= T_PARTIAL + 2 * NEG_PAGE && end <= T_PARTIAL + 3 * NEG_PAGE)
            {
                out.fill(0xAB);
                true
            } else {
                false
            }
        };
        {
            let mut mem = Mem::with_cap(&mut partial_reader, Limits::default(), 8);
            let mut buf = [0u8; 64];
            assert_eq!(mem.get(T_PARTIAL, &mut buf), Ok(()));
            assert_eq!(buf, [0xAB; 64]);
            // First miss on page 1 probes page 1 and negative-caches it.
            assert_eq!(mem.get(T_PARTIAL + NEG_PAGE, &mut buf), Err(false));
            let calls_after_first = page1_calls.get();
            assert_eq!(calls_after_first, 1);
            // Repeated reads to different offsets inside page 1 bail out in O(1) with ZERO reader calls.
            for off in [0x40u64, 0x200, 0x800, 0xF80] {
                assert_eq!(mem.get(T_PARTIAL + NEG_PAGE + off, &mut buf), Err(false));
            }
            assert_eq!(page1_calls.get(), calls_after_first, "negative 4 KiB page cache must eliminate repeat reads");
            assert_eq!(mem.stats.neg_cache_hits, 4);
            // Sibling readable page 2 in the same partial tile still succeeds cleanly.
            assert_eq!(mem.get(T_PARTIAL + 2 * NEG_PAGE + 0x80, &mut buf), Ok(()));
            assert_eq!(buf, [0xAB; 64]);
        }

        // Part B: whole 64 KiB `TileRead::Unreadable` negative cache.
        let tile_calls = std::cell::Cell::new(0usize);
        let byte_calls = std::cell::Cell::new(0usize);
        let mut rt = |t: u64, _out: &mut [u8]| {
            if t == T_UNREAD {
                tile_calls.set(tile_calls.get() + 1);
            }
            TileRead::Unreadable
        };
        let mut rb = |_a: u64, _out: &mut [u8]| {
            byte_calls.set(byte_calls.get() + 1);
            false
        };
        {
            let mut pool = Vec::new();
            let mut mem = Mem::with_pool(&mut rb, Some(&mut rt), Limits::default(), 8, BufPool::Borrowed(&mut pool, 8));
            let mut buf = [0u8; 64];
            for pg in 0..8u64 {
                assert_eq!(mem.get(T_UNREAD + pg * NEG_PAGE, &mut buf), Err(false));
            }
            assert_eq!(tile_calls.get(), 1, "TileRead::Unreadable must be queried once per tile");
            assert_eq!(byte_calls.get(), 0, "TileRead::Unreadable must never invoke byte fallback");
            assert_eq!(mem.stats.neg_cache_hits, 7);
        }
    }

    #[test]
    fn mem_scratch_reuses_bounded_tile_buffers_across_walks_and_trims_when_idle() {
        const TOP_VA: u64 = 0x24_0000_0000;
        // Chain 6 tiles together in one TLAS so walk 1 touches 6 tiles > max_bufs (4).
        let mut tiles_data: Vec<(u64, Vec<u8>)> = Vec::new();
        for i in 0..6u64 {
            let mut tile = vec![0u8; WALK_TILE as usize];
            if i == 0 {
                let root = (HEADER_BYTES / 8) as u32 | BOX32;
                let next_id = (WALK_TILE / 8) as u32 | BOX32;
                put(&mut tile, ROOT_AT, &[root]);
                put(&mut tile, HEADER_BYTES, &[next_id, INVALID, INVALID, INVALID]);
            } else if i < 5 {
                let next_id = (((i + 1) * WALK_TILE) / 8) as u32 | BOX32;
                put(&mut tile, 0, &[next_id, INVALID, INVALID, INVALID]);
            } else {
                put(&mut tile, 0, &[INVALID; 4]);
            }
            tiles_data.push((TOP_VA + i * WALK_TILE, tile));
        }

        let mut scratch = MemScratch::with_max_bufs(4);
        let s1 = walk_scene_with_scratch(
            &mut read_regions(&tiles_data),
            None,
            TOP_VA,
            &Limits::default(),
            &mut |_| true,
            &mut scratch,
        );
        assert_eq!(s1.top.nodes, 6);
        assert_eq!(s1.cut, None);
        assert_eq!(scratch.free_bufs.len(), 4, "retained scratch buffers must be bounded by max_bufs");
        let ptrs1: std::collections::HashSet<usize> =
            scratch.free_bufs.iter().map(|b| b.as_ptr() as usize).collect();

        // Second walk over 1 tile reuses existing warm buffers from `scratch.free_bufs`.
        let mut small_tile = empty().data;
        small_tile.resize(WALK_TILE as usize, 0);
        let small_regions = vec![(TOP_VA, small_tile)];
        let s2 = walk_scene_with_scratch(
            &mut read_regions(&small_regions),
            None,
            TOP_VA,
            &Limits::default(),
            &mut |_| true,
            &mut scratch,
        );
        assert_eq!(s2.top.nodes, 1);
        assert_eq!(scratch.free_bufs.len(), 4);
        let reused_count = scratch
            .free_bufs
            .iter()
            .filter(|b| ptrs1.contains(&(b.as_ptr() as usize)))
            .count();
        assert_eq!(reused_count, 4, "second walk must reuse warm scratch buffers without reallocating");

        // Idle trim releases buffers strictly after > MEM_SCRATCH_IDLE_FRAMES.
        scratch.last_used_frame = 10;
        scratch.trim_if_idle(10 + MEM_SCRATCH_IDLE_FRAMES);
        assert_eq!(scratch.free_bufs.len(), 4, "must retain buffers up to idle threshold");
        scratch.trim_if_idle(10 + MEM_SCRATCH_IDLE_FRAMES + 1);
        assert!(scratch.free_bufs.is_empty(), "must release idle buffers past threshold");
    }

    #[test]
    fn walk_captures_plain_uncompressed_far_node_on_cut_and_readable_diag() {
        const TOP_VA: u64 = 0x26_0000_0000;
        const BLAS_VA: u64 = 0x14_042b_c000;
        const FAR_OFF: u64 = 0x2000_0000; // 512 MiB
        const FAR_CHILD: u32 = (FAR_OFF / 8) as u32; // type 0 triangle at +512 MiB
        const PLAIN_W0: u32 = 0x8002_0006; // uncompressed BLAS (bit 24 clear)

        let blas_root = (HEADER_BYTES / 8) as u32 | BOX32;
        let mut blas0 = vec![0u8; WALK_TILE as usize];
        put(&mut blas0, 0, &[PLAIN_W0]);
        put(&mut blas0, ROOT_AT, &[blas_root]);
        put(&mut blas0, HEADER_BYTES, &[FAR_CHILD, INVALID, INVALID, INVALID]);

        let mut tlas = vec![0u8; WALK_TILE as usize];
        let top_root = (HEADER_BYTES / 8) as u32 | BOX32;
        let inst_off = HEADER_BYTES + BOX_BYTES;
        let inst_id = (inst_off / 8) as u32 | INSTANCE;
        put(&mut tlas, ROOT_AT, &[top_root]);
        put(&mut tlas, HEADER_BYTES, &[inst_id, INVALID, INVALID, INVALID]);
        put(&mut tlas, inst_off + 56, &[blas_root, (BLAS_VA >> 8) as u32]);

        // Case A: unreadable far child -> `cut_info` AND `far_node_diag` both capture hdr_w0, children.
        let regions_unr = vec![(TOP_VA, tlas.clone()), (BLAS_VA, blas0.clone())];
        let s_unr = walk_scene(&mut read_regions(&regions_unr), TOP_VA, &Limits::default(), &mut |_| true);
        let ci = s_unr.cut_info.expect("cut_info populated");
        assert_eq!(ci.reason, "node unreadable");
        assert_eq!(ci.hdr_w0, PLAIN_W0);
        assert!(!ci.compressed_hdr);
        assert_eq!(ci.parent_node, blas_root);
        assert_eq!(ci.parent_children, [FAR_CHILD, INVALID, INVALID, INVALID]);
        let fd = s_unr.far_node_diag.expect("far_node_diag populated on >= 16 MiB node");
        assert_eq!(fd.hdr_w0, PLAIN_W0);
        assert!(!fd.compressed_hdr);
        assert_eq!(fd.parent_children, [FAR_CHILD, INVALID, INVALID, INVALID]);

        // Case B: valid readable uncompressed far tile at +512 MiB -> no cut, yet `far_node_diag` fires!
        let mut far_tile = vec![0u8; WALK_TILE as usize];
        put(&mut far_tile, 48, &[1, 0, INVALID, 0x89]);
        let regions_ok = vec![(TOP_VA, tlas), (BLAS_VA, blas0), (BLAS_VA + FAR_OFF, far_tile)];
        let s_ok = walk_scene(&mut read_regions(&regions_ok), TOP_VA, &Limits::default(), &mut |_| true);
        assert_eq!(s_ok.cut, None);
        assert_eq!(s_ok.cut_info, None);
        assert_eq!(s_ok.bottoms[0].nodes, 2);
        let fd_ok = s_ok.far_node_diag.expect("far_node_diag must still capture readable >=16 MiB node");
        assert_eq!(fd_ok.reason, "far node >=16MiB");
        assert_eq!(fd_ok.node, FAR_CHILD);
        assert_eq!(fd_ok.hdr_w0, PLAIN_W0);
        assert!(!fd_ok.compressed_hdr);
        assert_eq!(fd_ok.parent_node, blas_root);
        assert_eq!(fd_ok.parent_children, [FAR_CHILD, INVALID, INVALID, INVALID]);
    }

    #[test]
    fn walk_rejects_invalid_compressed_header_without_chasing_far_marker() {
        const TOP_VA: u64 = 0x26_0000_0000;
        const BLAS_VA: u64 = 0x14_042b_c000;
        const FAR_OFF: u64 = 0x2000_0000; // 512 MiB
        const FAR_MARKER: u32 = (FAR_OFF / 8) as u32; // 0x0400_0000
        const COMPRESSED_W0: u32 = 0x8102_0006;

        let blas_root = (HEADER_BYTES / 8) as u32 | BOX32;
        let mut blas0 = vec![0u8; WALK_TILE as usize];
        // Compressed header failing `off_hier_mismatch`: expected
        // align_up(0x100 + 39*64, 128) = 0xb00, corrupted to 0xac0 (unaligned / missing 64 B pad).
        put(&mut blas0, 0, &[COMPRESSED_W0, 0x7ff, 0, 39]);
        put(&mut blas0, 40, &[0xac0]);
        put(&mut blas0, ROOT_AT, &[blas_root]);
        put(&mut blas0, 52, &[0x100, 0x40]);
        put(&mut blas0, HEADER_BYTES, &[FAR_MARKER, INVALID, INVALID, INVALID]);

        let mut tlas = vec![0u8; WALK_TILE as usize];
        let top_root = (HEADER_BYTES / 8) as u32 | BOX32;
        let inst_off = HEADER_BYTES + BOX_BYTES;
        let inst_id = (inst_off / 8) as u32 | INSTANCE;
        put(&mut tlas, ROOT_AT, &[top_root]);
        put(&mut tlas, HEADER_BYTES, &[inst_id, INVALID, INVALID, INVALID]);
        put(&mut tlas, inst_off + 56, &[blas_root, (BLAS_VA >> 8) as u32]);

        let mut far_tile = vec![0u8; WALK_TILE as usize];
        put(&mut far_tile, 48, &[1, 0, INVALID, 0x89]);
        let regions = vec![(TOP_VA, tlas), (BLAS_VA, blas0), (BLAS_VA + FAR_OFF, far_tile)];

        let mut seen = Vec::new();
        let mut inner = read_regions(&regions);
        let mut tracked_read = |va: u64, out: &mut [u8]| {
            seen.push(va);
            inner(va, out)
        };
        let s = walk_scene(&mut tracked_read, TOP_VA, &Limits::default(), &mut |_| true);
        let blas_tile = BLAS_VA & !(WALK_TILE - 1);
        let far_tile_va = (BLAS_VA + FAR_OFF) & !(WALK_TILE - 1);
        assert!(
            seen.iter().all(|&va| {
                (va >= TOP_VA && va < TOP_VA + WALK_TILE)
                    || (va >= blas_tile && va < blas_tile + WALK_TILE)
            }),
            "rejected compressed header must read only TLAS/BLAS header tiles: {seen:#x?}"
        );
        assert!(
            seen.iter().all(|&va| va < far_tile_va || va >= far_tile_va + WALK_TILE),
            "rejected compressed header must never probe remote +512 MiB tile: {seen:#x?}"
        );
        assert_eq!(s.cut, Some("compressed header rejected"));
        assert_eq!(s.far_node_diag, None);
        let ci = s.cut_info.expect("cut_info populated");
        assert_eq!(ci.reason, "compressed header rejected");
        assert!(ci.compressed_hdr);
        assert_eq!(ci.hdr_w0, COMPRESSED_W0);
        let rej = s.compressed_reject.expect("compressed_reject captured");
        assert_eq!(rej.level_va, BLAS_VA);
        assert_eq!(rej.reject_reason, "off_hier_mismatch");
        assert_eq!(rej.w0, COMPRESSED_W0);
        assert_eq!(rej.w4, 0x7ff);
        assert_eq!(rej.w12, 39);
        assert_eq!(rej.w40, 0xac0);
        assert_eq!(rej.w48, blas_root);
        assert_eq!(rej.w52, 0x100);
        assert_eq!(rej.w56, 0x40);
        assert_eq!(s.bottoms[0].tiles, vec![(blas_tile, WALK_TILE)]);
        assert!(s.bottoms[0].unreadable_tiles.is_empty());
    }

    #[test]
    fn compressed_blas_accepts_multiple_real_header_shapes_and_walks_o_n_tiles() {
        const COMPRESSED_W0: u32 = 0x8102_0006;
        // Real hardware `0x81020006` header shapes spanning BOTH odd and even `w12` leaf counts
        // across small (704 B / 1 KiB), medium (3 KiB / 128 KiB), and large (768 KiB / 1.2 MiB)
        // BLASes with positive and negative w56 (`w40 == align_up(w52 + w12 * 64, 128)`).
        let shapes: &[(u32, u32, u32, u32, u32, u32, u64)] = &[
            // (w4, w12, w40, w48, w52, w56, expected_total_bytes)
            // Odd w12 -> +64 B alignment pad to 128 B boundary:
            (0x000f, 0x0009, 0x00300, 0x00074, 0x0080, 0x0000_0040, 0x00400),
            (0x002e, 0x001b, 0x00800, 0x0016c, 0x0100, 0x0000_0040, 0x00bc0),
            (0x07ff, 39,     0x00b00, ((HEADER_BYTES / 8) as u32) | BOX32, 0x0100, 0x0000_0040, 0x20000),
            (0x3005, 0x1b45, 0x72000, 0x1801c, 0x4e80, 0xffff_9340, 0xc0180),
            // Even w12 -> exact w52 + w12 * 64 (already 128 B aligned):
            (0x000a, 0x0006, 0x00200, 0x0004c, 0x0080, 0x0000_0040, 0x002c0),
            (0x0037, 0x001e, 0x00900, 0x001b4, 0x0180, 0x0000_0040, 0x00e00),
            (0x07ff, 40,     0x00b00, ((HEADER_BYTES / 8) as u32) | BOX32, 0x0100, 0x0000_0040, 0x20000),
            (0x4b0d, 0x288e, 0xaa600, 0x2585c, 0x8280, 0xffff_5e40, 0x12c380),
        ];
        for &(w4, w12, w40, w48, w52, w56, expected) in shapes {
            let mut hdr = [0u8; COMPRESSED_HEADER_BYTES];
            put(&mut hdr, 0, &[COMPRESSED_W0, w4, 0, w12]);
            put(&mut hdr, 40, &[w40]);
            put(&mut hdr, ROOT_AT, &[w48]);
            put(&mut hdr, 52, &[w52, w56]);
            assert_eq!(
                compressed_blas_bytes_checked(&hdr),
                Ok(expected),
                "real compressed BLAS shape w4={w4:#x} w12={w12:#x} w40={w40:#x} w52={w52:#x} must pass"
            );
        }

        // End-to-end walk on the 128 KiB real shape (w4=0x7ff, w12=39, w40=0xb00, w52=0x100)
        // with a bogus +512 MiB far marker in the payload: must walk cleanly across its 2 tiles
        // with zero cuts, zero compressed_reject, and zero far-tile reads.
        const TOP_VA: u64 = 0x26_0000_0000;
        const BLAS_VA: u64 = 0x14_042b_0000;
        const FAR_OFF: u64 = 0x2000_0000;
        const FAR_MARKER: u32 = (FAR_OFF / 8) as u32;
        let blas_root = (HEADER_BYTES / 8) as u32 | BOX32;
        let mut blas = vec![0u8; 0x20000];
        put(&mut blas, 0, &[COMPRESSED_W0, 0x7ff, 0, 39]);
        put(&mut blas, 40, &[0xb00]);
        put(&mut blas, ROOT_AT, &[blas_root]);
        put(&mut blas, 52, &[0x100, 0x40]);
        put(&mut blas, HEADER_BYTES, &[FAR_MARKER, INVALID, INVALID, INVALID]);

        let mut tlas = vec![0u8; WALK_TILE as usize];
        let top_root = (HEADER_BYTES / 8) as u32 | BOX32;
        let inst_off = HEADER_BYTES + BOX_BYTES;
        let inst_id = (inst_off / 8) as u32 | INSTANCE;
        put(&mut tlas, ROOT_AT, &[top_root]);
        put(&mut tlas, HEADER_BYTES, &[inst_id, INVALID, INVALID, INVALID]);
        put(&mut tlas, inst_off + 56, &[blas_root, (BLAS_VA >> 8) as u32]);

        let regions = vec![(TOP_VA, tlas), (BLAS_VA, blas)];
        let mut inner = read_regions(&regions);
        let s = walk_scene(&mut inner, TOP_VA, &Limits::default(), &mut |_| true);
        assert_eq!(s.cut, None);
        assert_eq!(s.compressed_reject, None);
        assert_eq!(s.far_node_diag, None);
        assert_eq!(s.bottoms.len(), 1);
        assert_eq!(s.bottoms[0].span, (BLAS_VA, BLAS_VA + 0x20000));
        assert_eq!(s.bottoms[0].tiles, vec![(BLAS_VA, 0x20000)]);
        assert!(s.bottoms[0].unreadable_tiles.is_empty());
    }

    #[test]
    fn signed_negative_h56_resolves_parent_pointer_in_preceding_64k_tile() {
        const TOP_VA: u64 = 0x28_0000_0000;
        const PREV_TILE: u64 = 0x14_042a_0000;
        const BLAS_TILE: u64 = PREV_TILE + WALK_TILE; // 0x14_042b_0000
        const BLAS_VA: u64 = BLAS_TILE + 0x100; // 256 B past 64 KiB tile edge

        // Case 1: h56 = 0xFFFF_9440 (-27,584 B) with h52 = 0x100 on a BLAS at +0x100:
        // parent pointer for root at off=0x100 lands at BLAS_VA - 27,584 = 0x14_042a_9540
        // (inside PREV_TILE), with zero "parent pointer out of range" cut!
        let blas_root = (HEADER_BYTES / 8) as u32 | BOX32;
        let tri_off = HEADER_BYTES + BOX_BYTES;
        let tri_id = (tri_off / 8) as u32;
        let mut blas_mem = vec![0u8; WALK_TILE as usize];
        put(&mut blas_mem, ROOT_AT, &[blas_root]);
        put(&mut blas_mem, 52, &[0x100, 0xFFFF_9440]);
        put(&mut blas_mem, HEADER_BYTES, &[tri_id, INVALID, INVALID, INVALID]);
        put(&mut blas_mem, tri_off + 48, &[1, 0, INVALID, 0x89]);

        let mut tlas_mem = vec![0u8; WALK_TILE as usize];
        let top_root = (HEADER_BYTES / 8) as u32 | BOX32;
        let inst_off = HEADER_BYTES + BOX_BYTES;
        let inst_id = (inst_off / 8) as u32 | INSTANCE;
        put(&mut tlas_mem, ROOT_AT, &[top_root]);
        put(&mut tlas_mem, HEADER_BYTES, &[inst_id, INVALID, INVALID, INVALID]);
        put(&mut tlas_mem, inst_off + 56, &[blas_root, (BLAS_VA >> 8) as u32]);

        let regions = vec![(TOP_VA, tlas_mem.clone()), (BLAS_VA, blas_mem.clone())];
        let s = walk_scene(&mut read_regions(&regions), TOP_VA, &Limits::default(), &mut |_| true);
        assert_eq!(s.cut, None, "negative i32 h56 must not trigger parent pointer out of range");
        assert_eq!(s.bottoms.len(), 1);
        let b = &s.bottoms[0];
        assert_eq!(b.nodes, 2);
        let expected_p0 = BLAS_VA - 27_584; // root box at off=0x100 (k=4), shift=4 - (-6896) = 6900 -> d = -27584
        // Triangle leaf (`tri_id`) has `d = -27576 < 64` under negative `h56` and is skipped so
        // static BLAS leaves never falsely touch a preceding 64 KiB tile.
        assert_eq!(b.parents, Some((expected_p0, expected_p0 + 4)));
        assert_eq!(
            b.tiles,
            vec![(PREV_TILE, 2 * WALK_TILE)],
            "preceding 64 KiB tile holding negative-offset box parent pointer must be coalesced into tiles"
        );

        // Case 2: h56 = 0xFFFF_FF40 (-192 B) with h52 = 0x100: box parent at BLAS_VA - 192 = BLAS_TILE + 0x40.
        put(&mut blas_mem, 52, &[0x100, 0xFFFF_FF40]);
        let regions2 = vec![(TOP_VA, tlas_mem), (BLAS_VA, blas_mem)];
        let s2 = walk_scene(&mut read_regions(&regions2), TOP_VA, &Limits::default(), &mut |_| true);
        assert_eq!(s2.cut, None);
        assert_eq!(s2.bottoms[0].parents, Some((BLAS_VA - 192, BLAS_VA - 192 + 4)));
        assert_eq!(s2.bottoms[0].tiles, vec![(BLAS_TILE, WALK_TILE)]);
    }

    #[test]
    fn compact_0x80_header_tlas_instance_and_blas_triangle_walk_cleanly() {
        const TOP_VA: u64 = 0x2A_0000_0000;
        const BLAS_VA: u64 = 0x16_0000_0100;

        // Compact BLAS: 128 B header (`h52 = 0x80, h56 = 0x40`) + 64 B TRIANGLE root (`node = 0x10` at off=0x80).
        // Total size = 192 B (< 256 B) to also verify 128 B fallback read succeeds cleanly.
        let blas_root: u32 = 0x10; // (0x80 / 8) | type 0 (TRIANGLE)
        let mut blas = vec![0u8; 192];
        put(&mut blas, ROOT_AT, &[blas_root]);
        put(&mut blas, 52, &[0x80, 0x40]);
        put(&mut blas, 0x80 + 48, &[1, 0, INVALID, 0x89]);

        // Compact TLAS: 128 B header (`h52 = 0x80, h56 = 0x40`) + 128 B INSTANCE root (`node = 0x16` at off=0x80).
        let top_root: u32 = 0x16; // (0x80 / 8) | INSTANCE (6)
        let mut tlas = vec![0u8; 256];
        put(&mut tlas, ROOT_AT, &[top_root]);
        put(&mut tlas, 52, &[0x80, 0x40]);
        put(&mut tlas, 0x80 + 56, &[blas_root, (BLAS_VA >> 8) as u32]);

        let regions = vec![(TOP_VA, tlas), (BLAS_VA, blas)];
        let s = walk_scene(&mut read_regions(&regions), TOP_VA, &Limits::default(), &mut |_| true);
        assert_eq!(s.cut, None, "compact 0x80 TLAS and BLAS must walk without bad node id cut");
        assert_eq!(s.top.nodes, 1);
        assert_eq!(s.top.span, (TOP_VA, TOP_VA + 256));
        assert_eq!(s.top.parents, Some((TOP_VA + 0x40, TOP_VA + 0x44)));
        assert_eq!(s.referenced, vec![BLAS_VA]);
        assert_eq!(s.bottoms.len(), 1);
        assert_eq!(s.bottoms[0].nodes, 1);
        assert_eq!(s.bottoms[0].span, (BLAS_VA, BLAS_VA + 192));
        assert_eq!(s.bottoms[0].parents, Some((BLAS_VA + 0x40, BLAS_VA + 0x44)));
        assert_eq!(s.bottoms[0].cut, None);
    }
}

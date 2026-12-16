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

/// Whether a console BVH header has bit 24 ("compressed / dehydrated", as stored in
/// `*_bvh4.rpf` before `XboxBvhBuilder::Rehydrate*`) set in dword 0.
pub fn is_compressed_header(data: &[u8]) -> bool {
    data.len() >= 4 && ((word(data, 0) >> 24) & 1) != 0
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

/// Diagnostic details of the first truncation / unreadable tile encountered during a BVH walk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkCut {
    pub level_va: u64,
    pub node: u32,
    pub h52: u32,
    pub h56: u32,
    pub missing_tile: u64,
    pub reason: &'static str,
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
    /// runs; kept separate from `tiles` so `view_want::ask` is never spammed while `Reg::watch`
    /// can still detect when those tiles later become populated.
    pub unreadable_tiles: Vec<(u64, u64)>,
    /// why the walk left something out
    pub cut: Option<&'static str>,
    /// details of the first truncation / unreadable tile encountered in this structure
    pub cut_info: Option<WalkCut>,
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
}

/// The title's memory as a walk reads it: whole tiles in a bounded FIFO cache with buffer reuse;
/// a tile that cannot be read whole is read for the bytes asked only.
struct Mem<'r> {
    read: &'r mut dyn FnMut(u64, &mut [u8]) -> bool,
    tiles: std::collections::HashMap<u64, Option<Box<[u8]>>>,
    ring: std::collections::VecDeque<u64>,
    cache_cap: usize,
    live_tile_bufs: usize,
    bytes: u64,
    nodes: u64,
    lim: Limits,
}

/// a read refused: `Err(true)` the byte cap, `Err(false)` memory that cannot be read
type Got = Result<(), bool>;

impl<'r> Mem<'r> {
    fn with_cap(
        read: &'r mut dyn FnMut(u64, &mut [u8]) -> bool,
        lim: Limits,
        cache_cap: usize,
    ) -> Self {
        Self {
            read,
            tiles: Default::default(),
            ring: Default::default(),
            cache_cap: cache_cap.max(1),
            live_tile_bufs: 0,
            bytes: 0,
            nodes: 0,
            lim,
        }
    }

    fn new(read: &'r mut dyn FnMut(u64, &mut [u8]) -> bool, lim: Limits) -> Self {
        let cap = walk_cache_cap_for_avail_mb(crate::ram_telemetry::cached_avail_phys_mb());
        Self::with_cap(read, lim, cap)
    }

    fn get(&mut self, at: u64, out: &mut [u8]) -> Got {
        let end = at.checked_add(out.len() as u64).ok_or(false)?;
        let mut p = at;
        while p < end {
            let t = p & !(WALK_TILE - 1);
            let n = (end.min(t.saturating_add(WALK_TILE)) - p) as usize;
            let dst = &mut out[(p - at) as usize..][..n];
            if !self.tiles.contains_key(&t) {
                if self.bytes >= self.lim.bytes {
                    return Err(true);
                }
                let cap = self.cache_cap.max(1);
                let mut recycled = None;
                while self.tiles.len() >= cap {
                    if let Some(oldest) = self.ring.pop_front() {
                        if let Some(Some(buf)) = self.tiles.remove(&oldest) {
                            self.live_tile_bufs = self.live_tile_bufs.saturating_sub(1);
                            recycled = Some(buf);
                        }
                    } else {
                        self.tiles.clear();
                        self.live_tile_bufs = 0;
                        break;
                    }
                }
                self.bytes += WALK_TILE;
                let mut b = recycled.unwrap_or_else(|| vec![0u8; WALK_TILE as usize].into_boxed_slice());
                let whole = t.checked_add(WALK_TILE).is_some() && (self.read)(t, &mut b);
                if whole {
                    self.tiles.insert(t, Some(b));
                    self.live_tile_bufs += 1;
                    record_walk_cache_peak((self.live_tile_bufs as u64).saturating_mul(WALK_TILE));
                } else {
                    self.tiles.insert(t, None);
                }
                self.ring.push_back(t);
            }
            match &self.tiles[&t] {
                Some(b) => dst.copy_from_slice(&b[(p - t) as usize..][..n]),
                None => {
                    self.bytes += n as u64;
                    if !(self.read)(p, dst) {
                        return Err(false);
                    }
                }
            }
            p += n as u64;
        }
        Ok(())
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
fn walk(mem: &mut Mem, base: u64, roots: &[u32], top: bool, found: &mut Vec<(u64, u32)>) -> Reach {
    let mut r = Reach { base, span: (base, base), ..Default::default() };
    let mut hdr = [0u8; HEADER_BYTES];
    let mut unreadable = Vec::new();
    let note_cut = |r: &mut Reach, reason: &'static str, node: u32, h52: u32, h56: u32, missing_tile: u64, force: bool| {
        if force || r.cut.is_none() {
            r.cut = Some(reason);
        }
        if r.cut_info.is_none() {
            r.cut_info = Some(WalkCut { level_va: base, node, h52, h56, missing_tile, reason });
        }
    };
    if base.checked_add(WALK_SPAN).is_none() {
        note_cut(&mut r, "header unreadable", 0, 0, 0, base & !(WALK_TILE - 1), true);
        return r;
    }
    match mem.get(base, &mut hdr) {
        Ok(()) => {}
        Err(true) => {
            note_cut(&mut r, "byte cap", 0, 0, 0, base & !(WALK_TILE - 1), true);
            return r;
        }
        Err(false) => {
            touch(&mut unreadable, base, HEADER_BYTES as u64);
            r.unreadable_tiles = coalesce_tiles(unreadable);
            note_cut(&mut r, "header unreadable", 0, 0, 0, base & !(WALK_TILE - 1), true);
            return r;
        }
    }
    let mut tiles = Vec::new();
    touch(&mut tiles, base, HEADER_BYTES as u64);
    r.span.1 = base + HEADER_BYTES as u64;
    // the parent of node n at base + 4·(n / 64 − shift)
    let (h52, h56) = (word(&hdr, 52), word(&hdr, 56));
    let shift = (h52 != 0 || h56 != 0).then(|| (h52 >> 6) as i64 - (h56 >> 2) as i64);
    let mut parents: Option<(u64, u64)> = None;
    let mut seen: Vec<u64> = Vec::new();
    let mut stack = vec![word(&hdr, ROOT_AT)];
    stack.extend(roots.iter().rev());
    let mut node = [0u8; 128];
    while let Some(n) = stack.pop() {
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
        if !kind || off < HEADER_BYTES as u64 || off + size > WALK_SPAN {
            note_cut(&mut r, "bad node id", n, h52, h56, 0, false);
            continue;
        }
        let k = (off / 64) as usize;
        if seen.len() <= k / 64 {
            seen.resize(k / 64 + 1, 0);
        }
        if seen[k / 64] & 1 << (k % 64) != 0 {
            continue;
        }
        if r.nodes >= mem.lim.nodes || mem.nodes >= mem.lim.scene_nodes {
            note_cut(&mut r, "node cap", n, h52, h56, (base + off) & !(WALK_TILE - 1), true);
            break;
        }
        seen[k / 64] |= 1 << (k % 64);
        let at = base + off;
        let b = &mut node[..size as usize];
        match mem.get(at, b) {
            Ok(()) => {}
            Err(true) => {
                note_cut(&mut r, "byte cap", n, h52, h56, at & !(WALK_TILE - 1), true);
                break;
            }
            Err(false) => {
                touch(&mut unreadable, at, size);
                note_cut(&mut r, "node unreadable", n, h52, h56, at & !(WALK_TILE - 1), false);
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
            match base.checked_add_signed(d).filter(|_| d.unsigned_abs() <= WALK_SPAN) {
                Some(p) => {
                    parents = Some(parents.map_or((p, p + 4), |(lo, hi)| (lo.min(p), hi.max(p + 4))));
                    touch(&mut tiles, p, 4);
                }
                None => note_cut(&mut r, "parent pointer out of range", n, h52, h56, 0, false),
            }
        }
        match ty {
            BOX32 | 4 => stack.extend((0..4).rev().map(|c| word(b, 4 * c)).filter(|&c| c != INVALID && c != 0)),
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

/// What a ray traversal can read of the top level at `base` and of the bottom levels its
/// instance nodes reach, through `read` (copies `out.len()` bytes at an address; false when any
/// of them cannot be read). A bottom level is walked when `walk(address)` says so (one known
/// already need not be). Never more than `lim`; what was left out is in the `cut`s.
pub fn walk_scene(read: &mut dyn FnMut(u64, &mut [u8]) -> bool, base: u64, lim: &Limits, walk_bottom: &mut dyn FnMut(u64) -> bool) -> Scene {
    let mut mem = Mem::new(read, *lim);
    let mut found = Vec::new();
    let top = walk(&mut mem, base, &[], true, &mut found);
    let mut s = Scene { cut: top.cut, cut_info: top.cut_info, top, ..Default::default() };
    found.sort_unstable();
    found.dedup();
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
            }));
            break;
        }
        let addr = g[0].0;
        s.referenced.push(addr);
        if !walk_bottom(addr) {
            continue;
        }
        let roots: Vec<u32> = g.iter().take(WALK_ROOTS).map(|x| x.1).collect();
        let b = walk(&mut mem, addr, &roots, false, &mut Vec::new());
        s.cut = s.cut.or(b.cut);
        s.cut_info = s.cut_info.or(b.cut_info);
        s.bottoms.push(b);
    }
    s
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod walk_hardening_tests {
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
        // so `bvh_want::is_uninitialized_zero_header` keeps detecting uninitialized headers.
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
}

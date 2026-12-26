//! A look at what the rehydration passes left in memory (`UCL_BVH_DISPATCH_LOG=1`).
//!
//! A pass turns compact box nodes into full ones in place and stores each node's id into the
//! parent slot of every box child. A child id that is wrong sends that one dword anywhere within
//! 256 MiB. Some seconds after a structure's last pass its nodes are read back (through
//! `ReadProcessMemory`: the title may free them at any time): every box child must lie inside the
//! structure, and its parent slot must hold the node's id.
//!
//! The passes overwrite their input, so it is copied when the dispatch is recorded. What the child
//! words should have become is worked out from that copy: a wrong id that is in the copy already
//! came with the data, one that is not was made by the GPU (or the data came after the copy).
//!
//! The first look can come before the GPU got to the passes, so a structure that is not right is
//! looked at once more much later. What the GPU had at each tile of it (the title's page, a copy
//! of UCL's, nothing) is noted when the pass is recorded and at both looks.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::Duration;

use super::super::sparse::{tiles_seen, TileSeen};
use super::{BvhShader, Record, SrcHeader};

/// how long after its last pass a structure is looked at
const SETTLE_MS: u64 = 3000;
/// how long after that one that was not right is looked at again
const AGAIN_MS: u64 = 20_000;
const TILE: u64 = 0x1_0000;
/// findings logged in full
const TOLD: u32 = 200;
/// copies of input kept at a time, in all
const INPUT_BYTES: usize = 48 << 20;
static INPUT_HELD: AtomicUsize = AtomicUsize::new(0);

/// A pass's compact nodes as they were when it was recorded.
pub(super) struct Input {
    words: Vec<u32>,
    counted: usize,
}

impl std::fmt::Debug for Input {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}B", self.words.len() * 4)
    }
}

impl Drop for Input {
    fn drop(&mut self) {
        INPUT_HELD.fetch_sub(self.counted, Ordering::Relaxed);
    }
}

impl Input {
    fn take(at: u64, bytes: usize) -> Option<Arc<Self>> {
        if INPUT_HELD.fetch_add(bytes, Ordering::Relaxed) + bytes > INPUT_BYTES {
            INPUT_HELD.fetch_sub(bytes, Ordering::Relaxed);
            return None;
        }
        let mut input = Input { words: vec![0; bytes / 4], counted: bytes };
        read(at, &mut input.words).then(|| Arc::new(input))
    }
}

/// The four child words each node of a pass gets from its compact input. A group of 64 lanes has
/// a word per lane (children << 24 | boxes given), then the lanes' child ids one after another.
/// `None` for a node whose group makes no sense.
pub(super) fn expected(p: &Pass, input: &[u32]) -> Vec<Option<[u32; 4]>> {
    let stride = (64 * p.size / 4) as usize;
    let mut out = Vec::with_capacity(p.nodes as usize);
    for from in (0..p.nodes as usize).step_by(64) {
        let lanes = (p.nodes as usize - from).min(64);
        let group = input.get(from / 64 * stride..).unwrap_or(&[]);
        let mut at = lanes;
        for lane in 0..lanes {
            let count = group.get(lane).map_or(5, |w| (w >> 24) as usize);
            let ids = group.get(at..at + count.min(4));
            out.push(match ids {
                Some(ids) if count <= 4 => {
                    let mut w = [u32::MAX; 4];
                    w[..count].copy_from_slice(ids);
                    Some(w)
                }
                _ => None,
            });
            at = at.saturating_add(count);
        }
    }
    out
}

#[derive(Clone, Debug)]
pub(super) struct Pass {
    /// first node, from the structure's start
    pub at: u32,
    pub nodes: u32,
    pub limited: bool,
    /// bytes of a node, and its type in an id
    pub size: u32,
    pub kind: u32,
    pub input: Option<Arc<Input>>,
}

#[derive(Clone, Debug)]
pub(super) struct Structure {
    pub cpu: u64,
    pub frame: u64,
    pub ms: u64,
    pub parents: u32,
    pub first_box: u32,
    pub header: [u32; 16],
    pub passes: Vec<Pass>,
    /// where the GPU has it
    pub src: u64,
    /// per window tile: what the GPU had there at the record, the first look and the second
    pub seen: BTreeMap<u64, [TileSeen; 3]>,
    /// nodes not as their input says at the first look (None: not looked at yet)
    pub first: Option<usize>,
    /// passes over the same address were recorded again since
    pub again: bool,
}

impl Structure {
    /// Asks what the GPU has at the tiles of `[at, at + len)` of the structure.
    fn see(&mut self, when: usize, at: u64, len: u64) {
        let ws: Vec<u64> = ((self.src + at) / TILE..(self.src + at + len).div_ceil(TILE)).map(|t| t * TILE).collect();
        let tiles: Vec<_> = ws.iter().map(|&w| (w as usize, self.cpu.wrapping_add(w.wrapping_sub(self.src)) as usize)).collect();
        for (w, t) in ws.into_iter().zip(tiles_seen(&tiles)) {
            self.seen.entry(w).or_default()[when] = t;
        }
    }

    fn see_all(&mut self, when: usize) {
        for i in 0..self.passes.len() {
            let (at, len) = (self.passes[i].at as u64, self.passes[i].nodes as u64 * self.passes[i].size as u64);
            self.see(when, at, len);
        }
    }

    /// (not as the input says, all) nodes by what the GPU had at their tile.
    pub(super) fn by_tile(&self, unlike: &[(u32, Option<[u32; 4]>, [u32; 4])]) -> BTreeMap<[TileSeen; 3], (u32, u32)> {
        let at = |offset: u64| self.seen.get(&((self.src + offset) & !(TILE - 1))).copied().unwrap_or_default();
        let mut by: BTreeMap<_, (u32, u32)> = BTreeMap::new();
        for p in &self.passes {
            for i in 0..p.nodes as u64 {
                by.entry(at(p.at as u64 + i * p.size as u64)).or_default().1 += 1;
            }
        }
        for n in unlike {
            by.entry(at((n.0 & !7) as u64 * 8)).or_default().0 += 1;
        }
        by
    }
}

#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct Found {
    pub nodes: u64,
    pub children: u64,
    /// (node, slot, child id, where its parent store went, what is there)
    pub outside: Vec<(u32, u32, u32, u64, Option<u32>)>,
    /// (node id, child id, the slot's address, what is there)
    pub parent_differs: Vec<(u32, u32, u64, Option<u32>)>,
    pub unreadable: u32,
    /// nodes compared with their copied input
    pub compared: u64,
    /// (node id, its child words by the copy, its child words now)
    pub not_as_input: Vec<(u32, Option<[u32; 4]>, [u32; 4])>,
}

static WAITING: Mutex<Vec<Structure>> = Mutex::new(Vec::new());

pub(super) fn note(rec: &Record, thread_limit: u32) {
    if !rec.shader.is_rehydration() {
        return;
    }
    let (Some([x, y, z]), SrcHeader::Readable { src_va, cpu_va, words }) = (rec.groups, rec.src_header) else { return };
    let started = x.saturating_mul(y).saturating_mul(z).saturating_mul(64);
    let (size, kind) = if rec.shader == BvhShader::Box32Rehydration { (128, 5) } else { (64, 4) };
    let pass = Pass {
        at: rec.root_args[0],
        nodes: if thread_limit == 0 { started } else { started.min(thread_limit) },
        limited: thread_limit != 0,
        size,
        kind,
        input: Input::take(cpu_va + rec.root_args[0] as u64, started.div_ceil(64) as usize * 64 * size as usize),
    };
    let (at, len) = (pass.at as u64, pass.nodes as u64 * size as u64);
    let mut w = WAITING.lock().unwrap_or_else(|e| e.into_inner());
    for old in w.iter_mut().filter(|s| s.cpu == cpu_va && s.frame != rec.frame) {
        old.again = true;
    }
    let i = w.iter().rposition(|s| s.cpu == cpu_va && s.frame == rec.frame && s.first.is_none()).unwrap_or_else(|| {
        w.push(Structure {
            cpu: cpu_va,
            frame: rec.frame,
            ms: rec.ms,
            parents: rec.root_args[1],
            first_box: rec.root_args[2],
            header: words,
            passes: Vec::new(),
            src: src_va,
            seen: BTreeMap::new(),
            first: None,
            again: false,
        });
        w.len() - 1
    });
    w[i].passes.push(pass);
    w[i].ms = rec.ms;
    w[i].see(0, at, len);
    drop(w);
    static LOOKS: Once = Once::new();
    LOOKS.call_once(|| {
        let _ = std::thread::Builder::new().name("ucl-bvh-check".into()).spawn(look);
    });
}

fn look() {
    let (mut structures, mut gone, mut nodes, mut children, mut told) = (0u64, 0u64, 0u64, 0u64, 0u32);
    let (mut outside, mut differs, mut next) = (0u64, 0u64, 1u64);
    let (mut compared, mut unlike, mut unlike_told) = (0u64, 0u64, 0u32);
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let now = crate::hle::kernelx::page_log::now_ms();
        let ready: Vec<Structure> = {
            let mut w = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            let (ready, rest) = std::mem::take(&mut *w).into_iter().partition(|s| s.ms + if s.first.is_some() { SETTLE_MS + AGAIN_MS } else { SETTLE_MS } <= now);
            *w = rest;
            ready
        };
        for mut s in ready {
            s.see_all(if s.first.is_some() { 2 } else { 1 });
            let Some(f) = examine(&s, read) else {
                gone += 1;
                if let Some(n) = s.first {
                    crate::xlog_info!("BVH check: structure at {:#x} (frame {}) had {n} nodes not as their input says and is gone", s.cpu, s.frame);
                }
                continue;
            };
            if s.first.is_none() && !f.not_as_input.is_empty() {
                s.first = Some(f.not_as_input.len());
                WAITING.lock().unwrap_or_else(|e| e.into_inner()).push(s);
                continue;
            }
            if let Some(n) = s.first {
                crate::xlog_warn!(
                    "BVH check: second look at {:#x} (frame {}, at {:#x} for the GPU, passes recorded again since: {}): {n} nodes not as their input says at first, {} now; (wrong, all) by what the GPU had there at the record, the first look, the second: {:?}",
                    s.cpu, s.frame, s.src, s.again, f.not_as_input.len(), s.by_tile(&f.not_as_input),
                );
            }
            structures += 1;
            nodes += f.nodes;
            children += f.children;
            outside += f.outside.len() as u64;
            differs += f.parent_differs.len() as u64;
            compared += f.compared;
            unlike += f.not_as_input.len() as u64;
            if !f.not_as_input.is_empty() && unlike_told < TOLD {
                unlike_told += 1;
                // (those with a child outside first: they are what this is for)
                let bad = |own: u32| f.outside.iter().any(|o| o.0 == own);
                let mut list: Vec<_> = f.not_as_input.iter().collect();
                list.sort_by_key(|n| !bad(n.0));
                crate::xlog_warn!(
                    "BVH check: structure at {:#x} (frame {}): {} of {} nodes are not what their input says, {} of them with a child outside; (node, by the input, now) {:x?}",
                    s.cpu, s.frame, f.not_as_input.len(), f.compared,
                    f.not_as_input.iter().filter(|n| bad(n.0)).count(), &list[..list.len().min(16)],
                );
            }
            if (!f.outside.is_empty() || !f.parent_differs.is_empty()) && told < TOLD {
                told += 1;
                crate::xlog_warn!(
                    "BVH check: structure at {:#x} (frame {}, passes from {} ms): {} nodes, {} box children, {} children outside {:x?}, {} parent slots differ {:x?}, {} unreadable; passes {:x?}",
                    s.cpu, s.frame, s.ms, f.nodes, f.children,
                    f.outside.len(), &f.outside[..f.outside.len().min(24)],
                    f.parent_differs.len(), &f.parent_differs[..f.parent_differs.len().min(8)],
                    f.unreadable, &s.passes[..s.passes.len().min(30)],
                );
                // the child words of the nodes around the first ones: is it one slot, a cache line, a hole?
                for &(own, ..) in f.outside.iter().step_by(4).take(3) {
                    crate::xlog_warn!("BVH check: around node {own:#x}: {}", around(&s, own));
                }
            }
            if structures >= next {
                next *= 2;
                crate::xlog_info!(
                    "BVH check: {structures} structures looked at ({gone} were gone), {nodes} nodes, {children} box children: {outside} outside, {differs} parent slots differ; {compared} nodes compared with their input, {unlike} not alike"
                );
            }
        }
    }
}

/// The four child words of the nodes from 12 before `own` to 12 behind it.
fn around(s: &Structure, own: u32) -> String {
    let size = if own & 7 == 5 { 128i64 } else { 64 };
    let at = s.cpu as i64 + ((own >> 3) as i64) * 64;
    let node = |i: i64| {
        let mut w = [0u32; 4];
        let mark = if i == 0 { "*" } else { "" };
        if read((at + i * size) as u64, &mut w) { format!("{mark}{w:x?}") } else { format!("{mark}[unreadable]") }
    };
    (-12..=12).map(node).collect::<Vec<_>>().join(" ")
}

fn read(at: u64, out: &mut [u32]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let bytes = out.len() * 4;
    if crate::hle::kernelx::lazy::sparse_any(at as usize, bytes) {
        return false;
    }
    let mut n = 0usize;
    // SAFETY: the call checks the source; `out` is ours
    unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const _, out.as_mut_ptr() as *mut _, bytes, &mut n) != 0 && n == bytes }
}

/// None: another structure (or nothing) is there now.
pub(super) fn examine(s: &Structure, read: impl Fn(u64, &mut [u32]) -> bool) -> Option<Found> {
    let same = |read: &dyn Fn(u64, &mut [u32]) -> bool| {
        let mut h = [0u32; 16];
        read(s.cpu, &mut h) && h[1..10] == s.header[1..10]
    };
    if !same(&read) {
        return None;
    }
    let end = s.passes.iter().map(|p| p.at as u64 + p.nodes as u64 * p.size as u64).max()?;
    let mut f = Found::default();
    let mut words = Vec::new();
    for p in &s.passes {
        let stride = (p.size / 4) as usize;
        let by_input = p.input.as_ref().map(|i| expected(p, &i.words));
        for from in (0..p.nodes).step_by(512) {
            let count = (p.nodes - from).min(512);
            words.clear();
            words.resize(count as usize * stride, 0);
            if !read(s.cpu + p.at as u64 + from as u64 * p.size as u64, &mut words) {
                f.unreadable += count;
                continue;
            }
            for i in 0..count {
                let own_at = p.at + (from + i) * p.size;
                let own = (own_at >> 3) & 0x1fff_fff8 | p.kind;
                f.nodes += 1;
                if let Some(&want) = by_input.as_ref().and_then(|e| e.get((from + i) as usize)) {
                    let now: [u32; 4] = words[i as usize * stride..][..4].try_into().unwrap_or_default();
                    f.compared += 1;
                    if want != Some(now) {
                        f.not_as_input.push((own, want, now));
                    }
                }
                for slot in 0..4u32 {
                    let child = words[i as usize * stride + slot as usize];
                    if child == u32::MAX || child & 6 != 4 {
                        continue;
                    }
                    f.children += 1;
                    let to = (child << 3) & !63;
                    let parent = s.cpu + s.parents.wrapping_add((to.wrapping_sub(s.first_box) >> 4) & 0x0fff_fffc) as u64;
                    let mut there = [0u32];
                    let there = read(parent, &mut there).then_some(there[0]);
                    if to < s.first_box || to as u64 >= end {
                        f.outside.push((own, slot, child, parent, there));
                    } else if there != Some(own) {
                        f.parent_differs.push((own, child, parent, there));
                    }
                }
            }
        }
    }
    same(&read).then_some(f)
}

#[cfg(all(test, feature = "t-d3d12x-bind-pso"))]
mod tests {
    use super::*;

    /// a header, two leaves' room, parent slots in front of the nodes, a root with two children
    fn made() -> (Vec<u32>, Structure) {
        let mut m = vec![0u32; 4096 / 4];
        for (i, w) in m[..16].iter_mut().enumerate() {
            *w = 0x100 + i as u32;
        }
        let header: [u32; 16] = m[..16].try_into().unwrap();
        let (root, kids) = (0x400u32, 0x480u32);
        m[root as usize / 4..][..4].copy_from_slice(&[kids >> 3 | 4, (kids + 64) >> 3 | 4, u32::MAX, u32::MAX]);
        for k in 0..2 {
            m[(kids as usize + k * 64) / 4..][..4].copy_from_slice(&[8, u32::MAX, u32::MAX, u32::MAX]);
            // parents at 0x200, a dword for every 64 bytes from the first box on
            m[(0x200 + (kids as usize + k * 64 - 0x400) / 16) / 4] = root >> 3 | 5;
        }
        let pass = |at, nodes, size, kind| Pass { at, nodes, limited: true, size, kind, input: None };
        let passes = vec![pass(root, 1, 128, 5), pass(kids, 2, 64, 4)];
        (m, Structure { cpu: 0x10_0000, frame: 1, ms: 0, parents: 0x200, first_box: 0x400, header, passes, src: 0x24_0000_fc00, seen: BTreeMap::new(), first: None, again: false })
    }

    fn from(m: &[u32]) -> impl Fn(u64, &mut [u32]) -> bool + '_ {
        |at, out| {
            let i = (at as usize).wrapping_sub(0x10_0000) / 4;
            let Some(src) = m.get(i..i + out.len()) else { return false };
            out.copy_from_slice(src);
            true
        }
    }

    #[test]
    fn bvh_check_reads_the_child_lists_of_a_group_one_after_another() {
        let p = Pass { at: 0, nodes: 66, limited: true, size: 64, kind: 4, input: None };
        let mut input = vec![0u32; 2 * 1024];
        input[..64].fill(1 << 24);
        input[3] = 4 << 24 | 0xff;
        for (i, w) in input[64..64 + 67].iter_mut().enumerate() {
            *w = 100 + i as u32;
        }
        // the second group has two lanes, so its list starts behind two words
        input[1024..1024 + 4].copy_from_slice(&[2 << 24, 9 << 24, 7, 8]);
        let e = expected(&p, &input);
        const NO: u32 = u32::MAX;
        assert_eq!(e.len(), 66);
        assert_eq!(e[2], Some([102, NO, NO, NO]));
        assert_eq!(e[3], Some([103, 104, 105, 106]));
        assert_eq!(e[63], Some([166, NO, NO, NO]));
        assert_eq!((e[64], e[65]), (Some([7, 8, NO, NO]), None));
    }

    #[test]
    fn bvh_check_accepts_a_good_structure_and_names_what_is_wrong() {
        let (mut m, s) = made();
        let f = examine(&s, from(&m)).unwrap();
        assert_eq!((f.nodes, f.children, f.outside.len(), f.parent_differs.len()), (3, 2, 0, 0));

        // a child id beyond the last node: its parent store went to 0x200 + 0x800 / 16
        m[0x404 / 4] = 0xc00 >> 3 | 5;
        m[0x280 / 4] = 0x85;
        let f = examine(&s, from(&m)).unwrap();
        assert_eq!(f.outside, [(0x85, 1, 0x185, 0x10_0280, Some(0x85))]);

        // a parent slot that lost its value
        m[0x208 / 4] = 7;
        assert_eq!(examine(&s, from(&m)).unwrap().parent_differs, [(0x85, 0x94, 0x10_0208, Some(7))]);

        // the copied input: the root has two children, the second node none that makes sense
        let mut s = s;
        let mut words = vec![0u32; 2048];
        words[..3].copy_from_slice(&[2 << 24 | 3, 0x94, 0x9c]);
        s.passes[0].input = Some(Arc::new(Input { words, counted: 0 }));
        let f = examine(&s, from(&m)).unwrap();
        assert_eq!((f.compared, &f.not_as_input[..]), (1, &[(0x85, Some([0x94, 0x9c, u32::MAX, u32::MAX]), [0x94, 0x185, u32::MAX, u32::MAX])][..]));

        // by tile: the root's (0x400 behind 0xfc00) is a copy, and the one node that is wrong is there
        let copy = [TileSeen::Page, TileSeen::Copy, TileSeen::Copy];
        s.seen.insert(0x24_0001_0000, copy);
        assert_eq!(s.by_tile(&f.not_as_input), BTreeMap::from([(copy, (1, 3))]));
        s.src = 0x24_0000_fb80; // the root's tile is the one before now
        assert_eq!(s.by_tile(&f.not_as_input), BTreeMap::from([([TileSeen::Unknown; 3], (1, 1)), (copy, (0, 2))]));

        // the memory belongs to something else now
        m[3] = 0;
        assert_eq!(examine(&s, from(&m)), None);
    }
}

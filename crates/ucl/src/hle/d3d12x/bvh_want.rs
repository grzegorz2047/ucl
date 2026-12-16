//! What a ray traversal of the title's acceleration structures reads, asked of the GPU views.
//!
//! The title's shaders walk a top level from its root, jump through each instance node into a
//! bottom level by address and read parent pointers on the way back (`bvh`); only the view of
//! the top level is ever made. So the structures are walked on the CPU side of the views
//! (`bvh::walk_scene`) and every tile reached is asked for (`view_want::want`): when the view is
//! made, and again – once a frame at most – after the CPU wrote a tile a walk read.

use super::view_want::{self, Path};
use crate::gpu::bvh;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

/// top levels kept (the one walked least lately goes)
const TOPS: usize = 64;
/// bottom levels kept: past it all are forgotten (walked again with the next top level)
const BOTTOMS: usize = 1 << 16;
/// top levels walked again a frame
const A_FRAME: usize = 2;
/// Maximum backoff shift (`1 << 6 = 64` frames) for repeated transient-incomplete walks.
const MAX_RETRY_SHIFT: u8 = 6;
const TILE: u64 = bvh::WALK_TILE;

struct Top {
    va: u64,
    /// tiles of its own walk, and the CPU tiles they show (including unreadable watched tiles)
    tiles: Vec<(u64, u64)>,
    cpu: Vec<u64>,
    referenced: Vec<u64>,
    nodes: u64,
    stale: bool,
    /// a watched tile (top or referenced bottom) was written since the last walk
    dirty_write: bool,
    /// exponential backoff shift for consecutive transient-incomplete walks without progress
    retry_shift: u8,
    /// earliest `Reg::frame` eligible for a backoff retry when `!dirty_write`
    next_retry_frame: u64,
    walking: bool,
    /// the frame of its last walk, and `view_want::generation` then
    frame: u64,
    gen: (u64, u64),
}

struct Bottom {
    tiles: Vec<(u64, u64)>,
    cpu: Vec<u64>,
    nodes: u64,
    stale: bool,
    dirty_write: bool,
}

#[derive(Default)]
struct Reg {
    tops: Vec<Top>,
    bottoms: HashMap<u64, Bottom>,
    /// CPU tile (index) → the structures walked there (top level: address, bottom level: | 1)
    watch: HashMap<u64, Vec<u64>>,
    frame: u64,
    bottoms_stale: bool,
    /// writes found where a walk read (`mark_written`), so far
    writes: u64,
}

static REG: LazyLock<Mutex<Reg>> = LazyLock::new(Default::default);
/// whether `Reg::watch` has a tile
static WATCHING: AtomicBool = AtomicBool::new(false);

fn with<R>(f: impl FnOnce(&mut Reg) -> R) -> R {
    f(&mut REG.lock().unwrap_or_else(|e| e.into_inner()))
}

/// `UCL_BVH_WALK=0`: no walk, only the 64 KiB at a structure's address (as before)
fn on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let on = std::env::var("UCL_BVH_WALK").map_or(true, |v| v.trim() != "0");
        if !on {
            crate::xlog_info!("D3D12.X: UCL_BVH_WALK=0: acceleration structures are asked for 64 KiB from their address only");
        }
        on
    });
    *ON && super::bind::view_span().1 != 0
}

/// The title's bytes behind GPU address `va` (its CPU view), false when any cannot be read (a
/// page not committed, or decommitted while read: the kernel's copy fails, nothing faults).
fn read_title(va: u64, out: &mut [u8]) -> bool {
    let Some(c) = view_want::cpu_run(va, out.len() as u64) else { return false };
    unsafe { crate::hle::dstorage::read_own(c as usize, out.as_mut_ptr(), out.len()) }
}

fn ask(tiles: &[(u64, u64)]) {
    for &(at, len) in tiles {
        view_want::want(Path::Bvh, at, len);
    }
}

/// Whether a walk result represents a transient incomplete read (unwritten header or unreadable
/// tile that may become readable later) as opposed to a permanently malformed header (`bad node id`
/// / `parent pointer out of range`) or a complete/limit-capped walk.
///
/// `!r.unreadable_tiles.is_empty()` is independent transient-incomplete evidence so a box mixing a
/// malformed sibling (which records the first cut as `"bad node id"`) with an unreadable child tile
/// still retries without masking the first-cut diagnostic.
fn is_transient_incomplete(r: &bvh::Reach) -> bool {
    !r.unreadable_tiles.is_empty()
        || matches!(r.cut, Some("node unreadable" | "header unreadable"))
        || (r.nodes == 0 && !matches!(r.cut, Some("bad node id" | "parent pointer out of range")))
}

/// The CPU tiles (indices) the GPU tiles a walk of the structure at `base` reached or failed to
/// read show (its header's when both are empty: a write there makes it worth another walk).
/// `unreadable` tiles are watched ONLY in `Reg::watch`, never passed to `view_want::want`.
fn cpu_tiles_with(
    base: u64,
    tiles: &[(u64, u64)],
    unreadable: &[(u64, u64)],
    to_cpu: impl Fn(u64) -> u64,
) -> Vec<u64> {
    let header = [(base & !(TILE - 1), TILE)];
    let readable = if tiles.is_empty() && unreadable.is_empty() { &header[..] } else { tiles };
    let mut out: Vec<u64> = readable
        .iter()
        .chain(unreadable.iter())
        .flat_map(|&(at, len)| (0..len / TILE).map(move |k| at + k * TILE))
        .flat_map(|t| {
            let c = to_cpu(t);
            [c / TILE, (c + TILE - 1) / TILE]
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn cpu_tiles(base: u64, tiles: &[(u64, u64)], unreadable: &[(u64, u64)]) -> Vec<u64> {
    cpu_tiles_with(base, tiles, unreadable, view_want::cpu)
}

fn watch(w: &mut HashMap<u64, Vec<u64>>, cpu: &[u64], key: u64, on: bool) {
    for t in cpu {
        let keys = w.entry(*t).or_default();
        keys.retain(|&k| k != key);
        if on {
            keys.push(key);
        } else if keys.is_empty() {
            w.remove(t);
        }
    }
}

fn propagate_bottoms_stale(r: &mut Reg) {
    if !std::mem::take(&mut r.bottoms_stale) {
        return;
    }
    let Reg { tops, bottoms, .. } = r;
    for t in tops.iter_mut() {
        let mut any_stale = false;
        let mut any_written = false;
        for a in &t.referenced {
            if let Some(b) = bottoms.get(a) {
                if b.stale {
                    any_stale = true;
                }
                if b.dirty_write {
                    any_written = true;
                }
                if any_stale && any_written {
                    break;
                }
            }
        }
        if any_stale {
            t.stale = true;
        }
        if any_written {
            t.dirty_write = true;
            t.retry_shift = 0;
            t.next_retry_frame = 0;
        }
    }
}

fn view_made_lookup(r: &mut Reg, va: u64, gen: (u64, u64)) -> Option<Vec<(u64, u64)>> {
    let frame = r.frame;
    propagate_bottoms_stale(r);
    let t = r.tops.iter_mut().find(|t| t.va == va)?;
    if t.walking {
        return Some(Vec::new());
    }
    if t.stale {
        if t.dirty_write || (t.frame != frame && frame >= t.next_retry_frame) {
            return None;
        }
        if t.gen == gen {
            return Some(Vec::new());
        }
        t.gen = gen;
        let mut tiles = t.tiles.clone();
        let Reg { tops, bottoms, .. } = r;
        let t = tops.iter().find(|t| t.va == va)?;
        tiles.extend(t.referenced.iter().filter_map(|a| bottoms.get(a)).flat_map(|b| b.tiles.iter().copied()));
        return Some(tiles);
    }
    // asked for again only when asks were forgotten since
    if t.gen == gen {
        return Some(Vec::new());
    }
    t.gen = gen;
    let mut tiles = t.tiles.clone();
    let Reg { tops, bottoms, .. } = r;
    let t = tops.iter().find(|t| t.va == va)?;
    tiles.extend(t.referenced.iter().filter_map(|a| bottoms.get(a)).flat_map(|b| b.tiles.iter().copied()));
    Some(tiles)
}

/// An acceleration-structure view of the top level at `va` was made: what rays can read of it
/// and of its bottom levels is asked for; walked again only when the CPU wrote there since or
/// a transient-incomplete read is eligible for retry.
pub fn view_made(va: u64) {
    if !on() {
        return;
    }
    let gen = view_want::generation();
    let known = with(|r| view_made_lookup(r, va, gen));
    match known {
        Some(tiles) => ask(&tiles),
        None => walk(va),
    }
}

/// Once a frame: the top levels the CPU wrote (or whose bottom levels it wrote) since their
/// walk are walked again, `A_FRAME` at most, the least lately walked first.
pub fn frame() {
    if !on() {
        return;
    }
    for va in with(due) {
        walk(va);
    }
}

/// `frame` with the registry locked: the top levels to walk again
fn due(r: &mut Reg) -> Vec<u64> {
    r.frame += 1;
    propagate_bottoms_stale(r);
    let frame = r.frame;
    let mut due: Vec<(u64, u64)> = r
        .tops
        .iter()
        .filter(|t| t.stale && !t.walking && (t.dirty_write || frame >= t.next_retry_frame))
        .map(|t| (t.frame, t.va))
        .collect();
    due.sort_unstable();
    due.into_iter().take(A_FRAME).map(|d| d.1).collect()
}

/// Before a submit, the CPU pages written (`page` bytes each): the structures walked there are
/// walked again (`frame`).
pub fn written(dirty: &[usize], page: usize) {
    if !WATCHING.load(Ordering::Relaxed) || dirty.is_empty() {
        return;
    }
    with(|r| mark_written(r, dirty, page as u64));
}

fn mark_written(r: &mut Reg, dirty: &[usize], page: u64) {
    let mut keys = Vec::new();
    let mut last = u64::MAX;
    for &a in dirty {
        for t in a as u64 / TILE..=(a as u64 + page.max(1) - 1) / TILE {
            if t != last {
                last = t;
                keys.extend(r.watch.get(&t).into_iter().flatten().copied());
            }
        }
    }
    keys.sort_unstable();
    keys.dedup();
    r.writes += !keys.is_empty() as u64;
    let mut any_bottom_written = false;
    for k in keys {
        if k & 1 != 0 {
            let b_addr = k & !1;
            if let Some(b) = r.bottoms.get_mut(&b_addr) {
                b.stale = true;
                b.dirty_write = true;
                r.bottoms_stale = true;
                any_bottom_written = true;
            }
        } else if let Some(t) = r.tops.iter_mut().find(|t| t.va == k) {
            t.stale = true;
            t.dirty_write = true;
            t.retry_shift = 0;
            t.next_retry_frame = 0;
        }
    }
    if any_bottom_written {
        propagate_bottoms_stale(r);
    }
}

fn begin_walk(r: &mut Reg, va: u64) -> Option<(u64, u64)> {
    if r.tops.iter().any(|t| t.va == va && t.walking) {
        return None;
    }
    if !r.tops.iter().any(|t| t.va == va) {
        if r.tops.len() >= TOPS {
            if let Some(i) = (0..r.tops.len()).filter(|&i| !r.tops[i].walking).min_by_key(|&i| r.tops[i].frame) {
                let t = r.tops.swap_remove(i);
                watch(&mut r.watch, &t.cpu, t.va, false);
            }
        }
        r.tops.push(Top {
            va,
            tiles: Vec::new(),
            cpu: Vec::new(),
            referenced: Vec::new(),
            nodes: 0,
            stale: true,
            dirty_write: false,
            retry_shift: 0,
            next_retry_frame: 0,
            walking: false,
            frame: 0,
            gen: (0, 0),
        });
    }
    let t = r.tops.iter_mut().find(|t| t.va == va)?;
    t.walking = true;
    t.dirty_write = false;
    Some((r.frame, r.writes))
}

#[allow(clippy::too_many_arguments)]
fn finish_walk(
    r: &mut Reg,
    va: u64,
    frame: u64,
    writes: u64,
    gen: (u64, u64),
    s: &bvh::Scene,
    top_cpu: Vec<u64>,
    bottoms_cpu: Vec<Vec<u64>>,
    tiles: &mut Vec<(u64, u64)>,
    bottoms_cap: usize,
) -> (u64, u64) {
    let mut cleared_bottoms = false;
    if r.bottoms.len() + s.bottoms.len() > bottoms_cap {
        r.bottoms.clear();
        r.watch.retain(|_, keys| {
            keys.retain(|k| k & 1 == 0);
            !keys.is_empty()
        });
        for other in &mut r.tops {
            if !other.referenced.is_empty() {
                other.stale = true;
                other.retry_shift = 0;
                other.next_retry_frame = 0;
            }
        }
        cleared_bottoms = true;
    }
    // (a write the walk may have missed: all of it again next frame)
    let missed = r.writes != writes;
    let mut any_bottom_stale = false;
    for (b, cpu) in s.bottoms.iter().zip(bottoms_cpu) {
        if let Some(old) = r.bottoms.remove(&b.base) {
            watch(&mut r.watch, &old.cpu, b.base | 1, false);
        }
        watch(&mut r.watch, &cpu, b.base | 1, true);
        let b_stale = is_transient_incomplete(b) || missed;
        if b_stale {
            any_bottom_stale = true;
        }
        r.bottoms.insert(
            b.base,
            Bottom {
                tiles: b.tiles.clone(),
                cpu,
                nodes: b.nodes,
                stale: b_stale,
                dirty_write: missed,
            },
        );
    }
    let Reg { tops, bottoms, watch: w, bottoms_stale, .. } = r;
    let Some(t) = tops.iter_mut().find(|t| t.va == va) else {
        if any_bottom_stale {
            *bottoms_stale = true;
        }
        WATCHING.store(!w.is_empty(), Ordering::Relaxed);
        return (0, 0);
    };
    watch(w, &t.cpu, va, false);
    watch(w, &top_cpu, va, true);
    let known: Vec<&Bottom> = s.referenced.iter().filter_map(|a| bottoms.get(a)).collect();
    let any_ref_bottom_stale = any_bottom_stale || known.iter().any(|b| b.stale);
    if any_ref_bottom_stale {
        *bottoms_stale = true;
    }
    // (the bottom levels known already: their tiles again once asks were forgotten since)
    if t.gen != gen {
        let walked: std::collections::HashSet<u64> = s.bottoms.iter().map(|b| b.base).collect();
        tiles.extend(
            s.referenced
                .iter()
                .filter(|a| !walked.contains(a))
                .filter_map(|a| bottoms.get(a))
                .flat_map(|b| b.tiles.iter().copied()),
        );
    }
    let top_incomplete = is_transient_incomplete(&s.top);
    let dropped_cached_bottoms = cleared_bottoms && s.referenced.len() > s.bottoms.len();
    let total_nodes = s.top.nodes + known.iter().map(|b| b.nodes).sum::<u64>();
    let made_progress = total_nodes > t.nodes || s.top.tiles != t.tiles;
    let (stale, dirty_write, retry_shift, next_retry_frame) = if missed || dropped_cached_bottoms {
        (true, missed, 0, 0)
    } else if top_incomplete || any_ref_bottom_stale {
        let shift = if made_progress { 0 } else { t.retry_shift };
        let delay = 1u64 << shift;
        (true, false, shift.saturating_add(1).min(MAX_RETRY_SHIFT), frame.saturating_add(delay))
    } else {
        (false, false, 0, 0)
    };
    *t = Top {
        va,
        tiles: s.top.tiles.clone(),
        cpu: top_cpu,
        referenced: s.referenced.clone(),
        nodes: total_nodes,
        stale,
        dirty_write,
        retry_shift,
        next_retry_frame,
        walking: false,
        frame,
        gen,
    };
    WATCHING.store(!w.is_empty(), Ordering::Relaxed);
    (total_nodes, known.iter().flat_map(|b| &b.tiles).map(|x| x.1).sum::<u64>())
}

fn walk(va: u64) {
    let Some((frame, writes)) = with(|r| begin_walk(r, va)) else { return };
    let t0 = std::time::Instant::now();
    let s = bvh::walk_scene(&mut read_title, va, &bvh::Limits::default(), &mut |b| with(|r| r.bottoms.get(&b).is_none_or(|x| x.stale)));
    let us = t0.elapsed().as_micros();
    let gen = view_want::generation();
    let mut tiles: Vec<(u64, u64)> = s.top.tiles.iter().chain(s.bottoms.iter().flat_map(|b| &b.tiles)).copied().collect();
    let top_cpu = cpu_tiles(va, &s.top.tiles, &s.top.unreadable_tiles);
    let bottoms_cpu: Vec<Vec<u64>> = s.bottoms.iter().map(|b| cpu_tiles(b.base, &b.tiles, &b.unreadable_tiles)).collect();
    let (nodes, bottom_bytes) = with(|r| finish_walk(r, va, frame, writes, gen, &s, top_cpu, bottoms_cpu, &mut tiles, BOTTOMS));
    ask(&tiles);
    if let Some(c) = s.cut_info {
        static SEEN_CUTS: LazyLock<Mutex<std::collections::HashSet<(u64, u64, u32, u32, u32, u64, &'static str)>>> =
            LazyLock::new(Default::default);
        let first = {
            let mut g = SEEN_CUTS.lock().unwrap_or_else(|e| e.into_inner());
            g.len() < 32 && g.insert((va, c.level_va, c.node, c.h52, c.h56, c.missing_tile, c.reason))
        };
        if first {
            crate::xlog_warn!(
                "D3D12.X: acceleration structure walk cut (frame={frame}, tlas={va:#x}, level={:#x}, node={:#x}, h52={:#x}, h56={:#x}, missing_tile={:#x}, reason={})",
                c.level_va,
                c.node,
                c.h52,
                c.h56,
                c.missing_tile,
                c.reason,
            );
        }
    }
    static WALKS: AtomicU64 = AtomicU64::new(0);
    let n = WALKS.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let top_kib = s.top.tiles.iter().map(|x| x.1).sum::<u64>() >> 10;
        let cut = s.cut.map_or(String::new(), |c| format!(", truncated: {c}"));
        let parents = if s.top.nodes != 0 && s.top.parents.is_none() { ", no parent array" } else { "" };
        crate::xlog_info!(
            "D3D12.X: acceleration structure at {va:#x}: {nodes} nodes, {top_kib} KiB of top level, {} bottom levels ({} KiB) asked for; walk {us} µs{cut}{parents} (walk {n})",
            s.referenced.len(),
            bottom_bytes >> 10
        );
    }
}

#[cfg(test)]
mod tests;

//! The title's GPU view of its own memory, as the GPU is told about it.
//!
//! A retail title reserves two ranges for the same physical pages: one the CPU reads and writes,
//! and a GPU view the CPU cannot touch (`kernelx::mirrors`). It gives the GPU only addresses in
//! the GPU view: buffer views made by address, root views, vertex and index buffers, the
//! operands of memory operations. With the 16-window layout that view lies in view windows
//! (`Uma::is_view`), whose 64 KiB tiles get video memory, filled from the CPU's range, when an
//! address in them is first used (`sparse::map_mirror`).
//!
//! Every path that takes such an address from the title calls `want` with what it knows of the
//! range. The counters say which paths a title uses and how much of the view each asks for.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

/// The paths a GPU-view address reaches the GPU by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// a buffer view made by address (device #70 / #71)
    ViewAt = 0,
    /// a constant buffer view
    Cbv,
    /// a view of a buffer resource placed in the view
    BufferView,
    /// a buffer resource placed in the view
    PlacedBuffer,
    /// a root CBV / SRV / UAV (its size is not known)
    RootView,
    /// a vertex or index buffer
    VertexIndex,
    /// a memory operation of the list (copy, fill, write, timestamps, predication)
    MemoryOp,
    /// a wait on a value in memory
    Wait,
    /// a file read into the view
    FileRead,
    /// a Map of a resource in the view
    MapRead,
    /// a GPU copy or query resolve into a buffer in the view
    CopyInto,
    /// a root view of a two-pass mesh stage
    MeshStage,
    /// an acceleration-structure view (asked for from its root on: its size is not known)
    Bvh,
}

const PATHS: usize = 13;
const NAMES: [&str; PATHS] = [
    "views by address",
    "constant buffer views",
    "buffer views",
    "placed buffers",
    "root views",
    "vertex / index buffers",
    "memory operations",
    "waits",
    "file reads",
    "maps",
    "copies into it",
    "mesh stage views",
    "acceleration-structure views",
];

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
static CALLS: [AtomicU64; PATHS] = [ZERO; PATHS];
static BYTES: [AtomicU64; PATHS] = [ZERO; PATHS];

/// Tile spans a thread remembers having asked for (`asked_lately`).
const LATELY: usize = 32;
/// The tiles of a view window (64 KiB, `sparse::map_mirror`)
const TILE_SHIFT: u32 = 16;
/// An empty place of `ASKED`: a span no other is inside
const NO_SPAN: (u64, u64) = (u64::MAX, 0);

struct AskedCache {
    spans: [(u64, u64); LATELY],
    generation: (u64, u64),
    next: usize,
    last_hit: usize,
}

thread_local! {
    /// The tile spans (first and last 64 KiB tile) this thread asked for last, the generation
    /// they were asked in (`generation`: of the GPU views and of the asks forgotten since) and
    /// where the next one goes. A title binds the same vertex buffers and root views for draw after draw, on the
    /// thread that records the list, and root views at a new offset of the same tiles (a
    /// constant allocator moving on for each draw); asking again walks every tile of the range
    /// (`sparse::map_mirror`: a shared set).
    static ASKED: RefCell<AskedCache> = const {
        RefCell::new(AskedCache {
            spans: [NO_SPAN; LATELY],
            generation: (0, 0),
            next: 0,
            last_hit: 0,
        })
    };
}

/// What an ask is remembered under: the GPU views as they are (`kernelx::gpu_view_map_gen`) and
/// the asks `sparse` has forgotten so far (`sparse::mirror_asks_forgotten`). A tile given back
/// when the title decommits its source may be asked for again, and must be when the title
/// commits and binds that memory again: a thread that still remembered asking for it left the
/// tile unmapped, and the draw read zeros through the view (a mesh without vertices).
pub(super) fn generation() -> (u64, u64) {
    (crate::hle::kernelx::gpu_view_map_gen(), super::sparse::mirror_asks_forgotten())
}

/// Whether every tile of `[va, va + len)` lies in one of the tile spans this thread asked for
/// last (`LATELY` of them) in this `generation`; its span is remembered if not. A view that went
/// or came since, or an ask forgotten since, empties the memory. A range reaching one tile past
/// what was asked for is not in it.
fn asked_lately(va: u64, len: u64, generation: (u64, u64)) -> bool {
    let span = (va >> TILE_SHIFT, va.saturating_add(len.saturating_sub(1)) >> TILE_SHIFT);
    ASKED.with(|a| {
        let mut cache = a.borrow_mut();
        if cache.generation != generation {
            cache.spans = [NO_SPAN; LATELY];
            cache.generation = generation;
            cache.next = 0;
            cache.last_hit = 0;
        } else {
            let hot = cache.spans[cache.last_hit];
            if hot.0 <= span.0 && span.1 <= hot.1 {
                return true;
            }
            if let Some(pos) = cache.spans.iter().position(|&(first, last)| first <= span.0 && span.1 <= last) {
                cache.last_hit = pos;
                return true;
            }
        }
        let next = cache.next;
        cache.spans[next] = span;
        cache.last_hit = next;
        cache.next = (next + 1) % LATELY;
        false
    })
}

/// The title gave `[va, va + len)` to the GPU on `path` using a caller-supplied `gpu_view_demand::generation()`
/// snapshot (avoiding redundant generation atomic loads in callers that already snapshotted it).
pub(super) fn want_with_gen(path: Path, va: u64, len: u64, generation: (u64, u64)) -> bool {
    if va == 0 || len == 0 || !is_view(va) {
        return false;
    }
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::ViewWant);
    CALLS[path as usize].fetch_add(1, Ordering::Relaxed);
    let len = reach(path, va, len);
    // (what the CPU has not committed there gets no tile, but the GPU may still read it. Whether
    // it all could be mapped is for whoever hands out an address to ask: a descriptor of the
    // title's names the memory to shaders, which look at the ready mask)
    super::sparse::open_view_range(va as usize, len as usize);
    if !asked_lately(va, len, generation) {
        let queued = super::sparse::map_mirror(va as usize, len as usize) as u64;
        if queued != 0 {
            BYTES[path as usize].fetch_add(queued << TILE_SHIFT, Ordering::Relaxed);
        }
    }
    true
}

/// Whether `UCL_VIEW_REACH_MB` extends root/mesh/BVH asks beyond their natural span.
#[inline]
pub(super) fn has_reach_override() -> bool {
    reach_mb() != 0
}

fn reach_mb() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        let mb = std::env::var("UCL_VIEW_REACH_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0).min(4096);
        if mb != 0 {
            crate::xlog_info!("D3D12.X: UCL_VIEW_REACH_MB: root views, mesh stage views and acceleration structures are asked for {mb} MiB from their address on");
        }
        mb
    })
}

/// Whether `va` lies in a view window (false without the 16-window layout).
pub fn is_view(va: u64) -> bool {
    crate::gpu::uma::get().is_some_and(|u| u.is_view(va as usize))
}

/// The title gave `[va, va + len)` to the GPU on `path`: when it lies in a view window its
/// tiles are asked for (mapped and filled from the CPU's range at the next submit). True when
/// it was a view address.
pub fn want(path: Path, va: u64, len: u64) -> bool {
    if va == 0 || len == 0 || !is_view(va) {
        return false;
    }
    want_with_gen(path, va, len, generation())
}

/// `UCL_VIEW_REACH_MB=n` (an experiment): a view whose size the title does not give – a root
/// view, a mesh stage's root view, an acceleration structure – is asked for `n` MiB from its
/// address on instead of 64 KiB, as far as that still lies in a view window. Tiles whose CPU
/// pages are not committed get no video memory (`sparse::fill_later`), so the cost is what the
/// title really has there. Off (0) by default.
fn reach(path: Path, va: u64, len: u64) -> u64 {
    let mb = reach_mb();
    if mb == 0 {
        return len;
    }
    // `UCL_VIEW_REACH=bvh,root,mesh`: only those kinds (all three without it)
    static KINDS: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
    let kinds = KINDS.get_or_init(|| match std::env::var("UCL_VIEW_REACH") {
        Ok(v) => ["bvh", "root", "mesh"].map(|k| v.split(',').any(|x| x.trim().eq_ignore_ascii_case(k))),
        Err(_) => [true; 3],
    });
    let sizeless = match path {
        Path::Bvh => kinds[0],
        Path::RootView => kinds[1],
        Path::MeshStage => kinds[2],
        _ => false,
    };
    longer(sizeless, mb, len, |end| is_view(va.saturating_add(end - 1)))
}

/// `len`, or `mb` MiB when that is more, the path has no size (`sizeless`) and the last byte
/// of the longer range is still in a view window (`in_view`, by the length).
fn longer(sizeless: bool, mb: u64, len: u64, in_view: impl Fn(u64) -> bool) -> u64 {
    let want = mb << 20;
    if sizeless && want > len && in_view(want) { want } else { len }
}

/// The CPU address behind `va` (itself unless `va` lies in a GPU view of the title's memory,
/// in a view window or not: `sparse::cpu_of` asks `kernelx::mirrors`, a lock). Callers on a hot
/// path ask `is_view` first.
pub fn cpu(va: u64) -> u64 {
    super::sparse::cpu_of(va as usize) as u64
}

/// The CPU address behind `[va, va + len)` (`cpu`) when the range is one piece there: every later
/// 64 KiB page of it lies right behind the first (`cpu(b) == cpu(va) + (b - va)` at each page
/// boundary `b`). None when its pages are kept apart (the queue's page mappings,
/// `kernelx::mirrors`) or one of them lies outside the GPU view.
pub fn cpu_run(va: u64, len: u64) -> Option<u64> {
    let end = va.checked_add(len)?;
    let c = cpu(va);
    let mut b = (va | ((1 << TILE_SHIFT) - 1)).checked_add(1)?;
    while b < end {
        if cpu(b) != c.wrapping_add(b - va) {
            return None;
        }
        b = b.checked_add(1 << TILE_SHIFT)?;
    }
    Some(c)
}

/// (calls, bytes asked for) of each path so far: the 64 KiB tiles each path asked for first
/// (`sparse::map_mirror` queued them), not the length of every range given.
pub fn totals() -> [(u64, u64); PATHS] {
    std::array::from_fn(|i| (CALLS[i].load(Ordering::Relaxed), BYTES[i].load(Ordering::Relaxed)))
}

/// What was asked for between two `totals`: the paths with calls, for the periodic log line.
pub fn line(now: &[(u64, u64); PATHS], before: &[(u64, u64); PATHS]) -> Option<String> {
    let parts: Vec<String> = (0..PATHS)
        .filter(|&i| now[i].0 > before[i].0)
        .map(|i| format!("{} {} ({} KB new)", now[i].0 - before[i].0, NAMES[i], (now[i].1 - before[i].1) >> 10))
        .collect();
    (!parts.is_empty()).then(|| parts.join(", "))
}

#[cfg(test)]
mod reach_tests;

#[cfg(test)]
mod tests;

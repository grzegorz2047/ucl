//! Console unified memory (UMA). On the console CPU and GPU share memory and shaders reach
//! it through plain addresses in SGPRs. UCL keeps the title's graphics memory in regions
//! that D3D12 can open as heaps (`ID3D12Device3::OpenExistingHeapFromAddress`), so the GPU
//! works on them directly.
//!
//! A heap is smaller than 4 GiB, so memory is split into windows at `base + k · 4 GiB`.
//! The aperture has 4 windows by default and can grow to 8 or 16 with heap-backed shaders
//! (`UCL_HEAP_WINDOWS=1` + `UCL_UMA_WINDOWS=8|16`). The base is aligned to the aperture size,
//! so shaders compute the window index from `(address >> 32) - (base >> 32)` and the byte
//! offset from the low 32 bits. Allocations never straddle windows. With 16 windows, 6 of them
//! hold GPU views of the title's CPU memory (`Uma::view_reserve`), memory only the GPU reaches.
//!
//! Measured on Windows 11 + RX 9070 (2026-11-20): the heap must cover a fully committed
//! `VirtualAlloc` allocation (a reservation with partial commit is rejected); up to
//! 4095 MiB works (exactly 4 GiB is rejected), opening 4 GiB takes ~0.5 s.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};

/// VirtualAlloc: track CPU writes (GetWriteWatch)
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// allocation granularity (as VirtualAlloc)
pub const GRAIN: usize = 0x1_0000;
/// largest region D3D12 opens as a heap
pub const MAX_SIZE: usize = (4096 << 20) - GRAIN;
/// distance between windows
pub const WINDOW: usize = 1 << 32;
/// Legacy layout and the number of memory UAVs in the ABI root signature.
pub const MAX_WINDOWS: usize = 4;
/// Maximum number of windows addressable through the shared descriptor heap (`UCL_HEAP_WINDOWS=1`).
pub const MAX_HEAP_WINDOWS: usize = 16;

/// Maximum sparse VRAM windows reserved in runtime layouts (3 × 4 GiB = 12 GiB VA).
/// Keeping sparse VA capped at 12 GiB prevents huge startup `MEM_64K_PAGES` title heaps from
/// being pulled into sparse VRAM (which causes multi-minute tile-mapping stalls and multi-GB
/// sparse pool bloat), while still giving expanded 8/16-window layouts extra coherent windows.
pub(crate) const MAX_RUNTIME_SPARSE_WINDOWS: usize = 3;

/// View windows of the 16-window layout (`WindowKind::View`, 24 GiB): GPU views of the title's
/// CPU memory go there (`Uma::view_reserve`). A retail title reserves 24 GiB of 64 KiB pages as
/// a CPU view and the same again as a GPU-only view of it, and gives the GPU only addresses of
/// the second; outside the windows every shader read of it is 0.
pub const VIEW_WINDOWS: usize = 6;

/// View windows of a runtime layout of `windows` windows (none below 16: no room for them).
fn view_windows(windows: usize) -> usize {
    if windows == MAX_HEAP_WINDOWS { VIEW_WINDOWS } else { 0 }
}

/// Maximum number of committed coherent windows in an expanded runtime layout.
/// Always leaves 3 sparse VRAM windows (12 GiB) and the view windows: 1 coherent for 4-window,
/// 5 for 8-window, 7 for 16-window.
fn max_coherent_windows(windows: usize) -> usize {
    if windows > MAX_WINDOWS {
        windows.saturating_sub(MAX_RUNTIME_SPARSE_WINDOWS + view_windows(windows)).max(1)
    } else {
        1
    }
}

/// Maximum total committed coherent bytes for a runtime layout of `windows` windows.
fn max_coherent_bytes(windows: usize) -> usize {
    max_coherent_windows(windows) * MAX_SIZE
}

/// Split `total_coh` coherent bytes across `1..=max_coherent_windows(windows)` committed windows.
/// Honors `coherent` directly (clamped to `[GRAIN, max_coh * MAX_SIZE]`) so explicit sub-512 MiB
/// `UCL_COHERENT_MB` caps and the tighter Wine base headroom are never raised back to 512 MiB.
fn coherent_window_sizes(size: usize, coherent: usize, windows: usize) -> Vec<usize> {
    let max_coh = max_coherent_windows(windows);
    let total_coh = size
        .min(coherent)
        .clamp(GRAIN, max_coh * MAX_SIZE);
    let coh_wins = total_coh.div_ceil(MAX_SIZE).clamp(1, max_coh);
    let mut coh_sizes = Vec::with_capacity(coh_wins);
    let mut rem = total_coh;
    for _ in 0..coh_wins {
        let chunk = ((rem.min(MAX_SIZE) + GRAIN - 1) & !(GRAIN - 1)).clamp(GRAIN, MAX_SIZE);
        coh_sizes.push(chunk);
        rem = rem.saturating_sub(chunk);
    }
    coh_sizes
}

/// Exclusive upper bound for candidate 4 GiB window slot indices.
/// Expanded apertures stay below the 40-bit console GPU VA limit (`1 TiB`).
fn slot_limit(windows: usize) -> usize {
    if windows > MAX_WINDOWS { 1 << (40 - 32) } else { 512 }
}

/// Requested runtime UMA window count (`UCL_UMA_WINDOWS=4|8|16`, default 4).
/// Layouts wider than 4 windows require `UCL_HEAP_WINDOWS=1`. Under Wine, a title that
/// previously reserved a GPU-only view outside the 4-window aperture (`uma_views.txt`)
/// automatically opts into 16 heap windows unless overridden by env.
pub(crate) fn configured_runtime_windows() -> usize {
    let Ok(val) = std::env::var("UCL_UMA_WINDOWS") else {
        if auto_view_windows_enabled() && crate::gpu::recomp::pso::heap_windows() {
            return MAX_HEAP_WINDOWS;
        }
        return MAX_WINDOWS;
    };
    let n = val.trim().parse::<usize>().unwrap_or(0);
    if !matches!(n, MAX_WINDOWS | 8 | MAX_HEAP_WINDOWS) {
        crate::xlog_warn!("UMA: UCL_UMA_WINDOWS={val:?} must be 4, 8, or 16 – using {MAX_WINDOWS}");
        return MAX_WINDOWS;
    }
    if n > MAX_WINDOWS && !crate::gpu::recomp::pso::heap_windows() {
        crate::xlog_warn!("UMA: UCL_UMA_WINDOWS={n} requires UCL_HEAP_WINDOWS=1 – using {MAX_WINDOWS}");
        return MAX_WINDOWS;
    }
    n
}

fn views_file() -> std::path::PathBuf {
    crate::state::data_dir().join("cache").join("uma_views.txt")
}

/// Record that this title reserved a GPU-only view (`mirrors`) while running without view
/// windows, so subsequent launches under Wine enable the 16-window heap layout automatically.
pub(crate) fn note_needs_view_windows() {
    static NOTED: AtomicBool = AtomicBool::new(false);
    if NOTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let f = views_file();
    if !f.is_file() {
        if let Some(d) = f.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(&f, "1\n");
        crate::xlog_info!("UMA: title reserved a GPU-only view outside memory windows – enabling 16 heap windows (6 view windows) from the next run");
    }
}

/// True under Wine when neither `UCL_UMA_WINDOWS` nor `UCL_HEAP_WINDOWS` is explicitly set and
/// a prior run of this title recorded `uma_views.txt`.
pub(crate) fn auto_view_windows_enabled() -> bool {
    if !crate::util::under_wine() {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("UCL_UMA_WINDOWS").is_none()
            && std::env::var_os("UCL_HEAP_WINDOWS").is_none()
            && views_file().is_file()
    })
}

/// bytes of sparse window 0 only 32-bit descriptor heaps get (`Uma::desc_range`)
const DESC_HEADROOM: usize = 512 << 20;
/// cap on the eager committed coherent window in `for_runtime` (per-draw args, readback buffers)
const RUNTIME_COMMITTED_CAP: usize = 512 << 20;
/// Default sparse window 0 cap under Wine (1280 MiB = 512 MiB descriptor headroom + 768 MiB
/// title allocations; saves 1408 hardware CPU page tables on PS5 vs a 4 GiB window while any
/// general `sparse_alloc` overflow spills cleanly to window 1). Override: `UCL_SPARSE_WINDOW0_MB`.
const WINE_SPARSE_WINDOW0_CAP: usize = 1280 << 20;
/// Default cap for upper sparse windows (`k > 0`) under Wine (3584 MiB; saves 256 hardware CPU
/// page tables per materialized window while preserving generous headroom before spilling into
/// the next sparse window). Override: `UCL_SPARSE_WINDOW_MB`.
const WINE_SPARSE_WINDOW_CAP: usize = 3584 << 20;
/// Default D3D12 backing buffer cap for GPU-view windows under Wine: full 4 GiB (`WINDOW`) so a
/// multi-window contiguous GPU view of CPU memory never develops an unmapped hole between slots.
/// Override for experiments: `UCL_VIEW_WINDOW_MB`, one size for all of them or a comma-separated
/// size per view window in order (`3072,2048`). A window the list does not name stays full.
const WINE_VIEW_WINDOW_CAP: usize = WINDOW;
/// Alignment for capped window sizes (matches 2 MiB direct-memory / hardware page-table granules).
const WINDOW_CAP_ALIGN: usize = 2 << 20;

fn parse_window_cap_mb(env: Option<&str>, default: usize, min_bytes: usize) -> usize {
    let raw = env
        .and_then(|s| s.trim().parse::<usize>().ok())
        .and_then(|mb| mb.checked_mul(1 << 20))
        .unwrap_or(default);
    let clamped = raw.clamp(min_bytes, WINDOW);
    if clamped == WINDOW {
        WINDOW
    } else {
        ((clamped + WINDOW_CAP_ALIGN - 1) & !(WINDOW_CAP_ALIGN - 1)).min(WINDOW)
    }
}

fn sparse_window_cap_for(k: usize, env_w0: Option<&str>, env_other: Option<&str>, under_wine: bool) -> usize {
    if k == 0 {
        let min_w0 = DESC_HEADROOM + (128 << 20);
        let default = if under_wine { WINE_SPARSE_WINDOW0_CAP } else { WINDOW };
        parse_window_cap_mb(env_w0, default, min_w0)
    } else {
        let min_other = 256 << 20;
        let default = if under_wine { WINE_SPARSE_WINDOW_CAP } else { WINDOW };
        parse_window_cap_mb(env_other, default, min_other)
    }
}

/// Buffer cap of each view window. One value caps them all; in a list each value caps its own
/// window, and a window without a (readable) value keeps the default.
fn view_window_caps_for(env: Option<&str>, under_wine: bool) -> [usize; VIEW_WINDOWS] {
    let default = if under_wine { WINE_VIEW_WINDOW_CAP } else { WINDOW };
    let list: Vec<&str> = env.map(|s| s.split(',').collect()).unwrap_or_default();
    std::array::from_fn(|i| {
        let own = if list.len() == 1 { Some(list[0]) } else { list.get(i).copied() };
        parse_window_cap_mb(own, default, 256 << 20)
    })
}

fn configured_sparse_window_cap(k: usize) -> usize {
    let w0 = std::env::var("UCL_SPARSE_WINDOW0_MB").ok();
    let other = std::env::var("UCL_SPARSE_WINDOW_MB").ok();
    sparse_window_cap_for(k, w0.as_deref(), other.as_deref(), crate::util::under_wine())
}

fn configured_view_window_caps() -> [usize; VIEW_WINDOWS] {
    let env = std::env::var("UCL_VIEW_WINDOW_MB").ok();
    view_window_caps_for(env.as_deref(), crate::util::under_wine())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum WindowKind {
    None,
    Committed(usize),
    /// Sparse VRAM window with usable size `<= WINDOW`. When `< WINDOW`, `[cap, WINDOW)` is
    /// reserved `PAGE_NOACCESS` and excluded from `sparse_free` so allocations never land in the
    /// gap or straddle across windows.
    Sparse(usize),
    /// GPU views of the title's CPU memory (`view_reserve`): reserved PAGE_NOACCESS across the
    /// full contiguous `VIEW_WINDOWS * WINDOW` span, never committed nor write-watched. The inner
    /// `usize` (`<= WINDOW`) caps the D3D12 backing reserved buffer & UAV size per window.
    View(usize),
}

pub struct Uma {
    base: usize,
    kinds: Vec<WindowKind>,
    /// VirtualAlloc base pointers owned by this Uma (freed on Drop)
    win_allocs: Vec<usize>,
    inner: Mutex<Inner>,
    /// free ranges of the sparse windows (address → length) and the reservations in them
    sparse_free: Mutex<(BTreeMap<usize, usize>, BTreeMap<usize, usize>)>,
    /// the same for the view windows (`view_reserve`)
    views: Mutex<(BTreeMap<usize, usize>, BTreeMap<usize, usize>)>,
    /// the committed windows are not the GPU's memory: it has copies of them (`set_shadowed`)
    shadowed: AtomicBool,
    /// UCL's own pool in window 0 for `Arena` blocks: (start, end, free blocks). The title
    /// cannot take it – a title that commits all of unified memory at start (game
    /// D: 2046 of 2048 MB) left no room for draw arguments, and draws were skipped.
    pool: Mutex<(usize, usize, Vec<usize>)>,
    /// windows remade as driver heaps (`hle::d3d12x::uma_driver`), one bit each
    driver: std::sync::atomic::AtomicU32,
}

/// bytes of UCL's arena pool (`Uma::new`)
pub const POOL: usize = 64 << 20;

#[derive(Default)]
struct Inner {
    /// free ranges: offset → length (coalesced)
    free: BTreeMap<usize, usize>,
    /// live allocations: offset → length
    used: BTreeMap<usize, usize>,
    /// running total of bytes in `used`
    used_bytes: usize,
    /// high-water mark of `used_bytes` over this `Uma`'s lifetime
    peak_used_bytes: usize,
}

/// Carve an `align`-aligned block of `size` bytes from `free` within `[lo_bound, hi_bound)`.
/// When `single_window` is true and `size <= WINDOW`, the returned block never straddles a
/// 4 GiB window boundary.
fn take_sparse_in(
    g: &mut (BTreeMap<usize, usize>, BTreeMap<usize, usize>),
    lo_bound: usize,
    hi_bound: usize,
    size: usize,
    align: usize,
    single_window: bool,
) -> Option<usize> {
    if lo_bound >= hi_bound {
        return None;
    }
    let first_fit = |(&o, &l): (&usize, &usize)| {
        let lo = o.max(lo_bound);
        let hi = o.saturating_add(l).min(hi_bound);
        if lo >= hi {
            return None;
        }
        let mut at = (lo.checked_add(align - 1)?) & !(align - 1);
        while at.checked_add(size).is_some_and(|e| e <= hi) {
            if !single_window || size > WINDOW || at / WINDOW == (at + size - 1) / WINDOW {
                return Some((o, l, at));
            }
            let next_win = (at / WINDOW + 1).checked_mul(WINDOW)?;
            at = (next_win.checked_add(align - 1)?) & !(align - 1);
        }
        None
    };
    let first = g.0.first_key_value()?;
    let found = first_fit(first).or_else(|| {
        // Disjoint free ranges mean only the immediate predecessor can cross lo_bound.
        // Check it first, then search the starts inside the bounds in address order.
        g.0.range(..lo_bound).next_back().and_then(first_fit)
            .or_else(|| g.0.range(lo_bound..hi_bound).find_map(first_fit))
    });
    let (start, len, at) = found?;
    g.0.remove(&start);
    if at > start {
        g.0.insert(start, at - start);
    }
    if at + size < start + len {
        g.0.insert(at + size, start + len - (at + size));
    }
    g.1.insert(at, size);
    Some(at)
}

/// The reservation of `take_sparse_in` at `p` goes back to the free ranges (merged with its
/// neighbours): its bytes.
fn give_back(g: &mut (BTreeMap<usize, usize>, BTreeMap<usize, usize>), p: usize) -> Option<usize> {
    let size = g.1.remove(&p)?;
    let (mut start, mut len) = (p, size);
    if let Some((&o, &l)) = g.0.range(..p).next_back() {
        if o + l == p {
            g.0.remove(&o);
            start = o;
            len += l;
        }
    }
    if let Some(l) = g.0.remove(&(p + size)) {
        len += l;
    }
    g.0.insert(start, len);
    Some(size)
}

/// The reservation of `take_sparse_in` holding `p`: (start, bytes).
fn reservation_at(g: &(BTreeMap<usize, usize>, BTreeMap<usize, usize>), p: usize) -> Option<(usize, usize)> {
    g.1.range(..=p).next_back().map(|(&a, &l)| (a, l)).filter(|&(a, l)| p < a + l)
}

/// `VirtualAlloc` of `len` bytes exactly at `at` (false: Windows has something there, or put
/// it elsewhere – then nothing stays reserved).
fn reserve_exactly(at: usize, len: usize, flags: u32, protect: u32) -> bool {
    let p = unsafe { VirtualAlloc(at as *const std::ffi::c_void, len, flags, protect) };
    if p as usize != at {
        if !p.is_null() {
            unsafe { VirtualFree(p, 0, MEM_RELEASE) };
        }
        return false;
    }
    true
}

impl Uma {
    /// Commit `size` bytes (split into as few equal windows as fit, at most 4) at the first
    /// free 16 GiB-aligned address from 16 GiB up, with remaining windows reserved as sparse.
    pub fn new(size: usize) -> Option<Uma> {
        let size = ((size + GRAIN - 1) & !(GRAIN - 1)).max(GRAIN);
        let n = size.div_ceil(MAX_SIZE).clamp(1, MAX_WINDOWS);
        let mut u = Uma::with_windows(n, (size.div_ceil(n) + GRAIN - 1) & !(GRAIN - 1))?;
        u.reserve_sparse_windows();
        u.reserve_pool(POOL);
        Some(u)
    }

    /// UCL's arena pool: `bytes` at the end of the first committed window taken now, before
    /// the title can (a quarter of that window at most); the title's allocations still start
    /// at the window's start.
    pub fn reserve_pool(&self, bytes: usize) {
        let Some(win) = self.kinds.iter().position(|w| matches!(w, WindowKind::Committed(_))) else { return };
        let win_size = self.window(win).1;
        let bytes = (bytes.min(win_size / 4) / ARENA_BLOCK) * ARENA_BLOCK;
        if bytes == 0 {
            return;
        }
        let at = {
            let mut g = self.inner.lock().unwrap();
            // the free range of the committed window that reaches furthest, its last `bytes`
            let Some((start, len)) = g.free.iter().filter(|(&o, &l)| o / WINDOW == win && l >= bytes).max_by_key(|(&o, &l)| o + l).map(|(&o, &l)| (o, l)) else { return };
            let at = (start + len - bytes) & !(GRAIN - 1);
            if at < start {
                return;
            }
            g.free.remove(&start);
            if at > start {
                g.free.insert(start, at - start);
            }
            if at + bytes < start + len {
                g.free.insert(at + bytes, start + len - at - bytes);
            }
            g.used.insert(at, bytes);
            g.used_bytes = g.used_bytes.saturating_add(bytes);
            g.peak_used_bytes = g.peak_used_bytes.max(g.used_bytes);
            at
        };
        let p = self.base + at;
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, bytes) };
        *self.pool.lock().unwrap() = (p, p + bytes, (p..p + bytes).step_by(ARENA_BLOCK).rev().collect());
    }

    /// Diagnostic: how the committed window stands: free bytes in it in total, the largest free
    /// run, the bytes in use, and UCL's pool blocks left.
    pub fn committed_state(&self) -> (usize, usize, usize, usize) {
        let Some(win) = self.kinds.iter().position(|w| matches!(w, WindowKind::Committed(_))) else { return (0, 0, 0, 0) };
        let g = self.inner.lock().unwrap();
        let mine = |o: usize| o / WINDOW == win;
        let (mut free, mut largest) = (0usize, 0usize);
        for (_, &l) in g.free.iter().filter(|(&o, _)| mine(o)) {
            free += l;
            largest = largest.max(l);
        }
        let used = g.used.iter().filter(|(&o, _)| mine(o)).map(|(_, &l)| l).sum();
        drop(g);
        (free, largest, used, self.pool.lock().unwrap().2.len())
    }

    /// A block of `ARENA_BLOCK` bytes from UCL's pool (None: the pool is used up or absent).
    fn pool_block(&self) -> Option<usize> {
        self.pool.lock().unwrap().2.pop()
    }

    /// Runtime layout: windows 0..3 (12 GiB) reserved as write-watched sparse VRAM windows
    /// (window 0 holds 32-bit-addressed descriptor heaps + buffers + XMem, windows 1..2 hold
    /// large title reservations and overflow), and window 3 as a smaller committed coherent
    /// window (`OpenExistingHeapFromAddress`) for per-draw arguments and CPU readback buffers.
    pub fn for_runtime(size: usize) -> Option<Uma> {
        Self::for_runtime_with(size, RUNTIME_COMMITTED_CAP)
    }

    /// `for_runtime` with a coherent window of up to `coherent` bytes (`coherent_hint`).
    pub fn for_runtime_with(size: usize, coherent: usize) -> Option<Uma> {
        Self::reserve_runtime(size, coherent, MAX_WINDOWS).or_else(|| Self::new(size))
    }

    /// `for_runtime_with` using `windows` total shader-visible windows: up to 3 sparse VRAM
    /// windows followed by `coh_wins` committed coherent windows sized to hold `coherent` bytes
    /// (up to `max_coherent_windows(windows)`), then, with 16, `VIEW_WINDOWS` view windows.
    pub fn for_runtime_windows(size: usize, coherent: usize, windows: usize) -> Option<Uma> {
        let windows = if matches!(windows, MAX_WINDOWS | 8 | MAX_HEAP_WINDOWS) { windows } else { MAX_WINDOWS };
        Self::reserve_runtime(size, coherent, windows)
    }

    /// The layout: sparse windows (at most `MAX_RUNTIME_SPARSE_WINDOWS`), then the coherent
    /// windows, then (16 windows only) the view windows. With view windows the whole aperture
    /// is reserved – the coherent windows' uncommitted tails and the windows after the views
    /// too, PAGE_NOACCESS – so Windows never places anything at an address shaders read as a
    /// window (it read the memory of whatever was there, or of window 0).
    fn reserve_runtime(size: usize, coherent: usize, windows: usize) -> Option<Uma> {
        let coh_wins = coherent_window_sizes(size, coherent, windows).len();
        let sparse_wins = (windows - coh_wins).min(MAX_RUNTIME_SPARSE_WINDOWS);
        let sparse_caps: Vec<usize> = (0..sparse_wins).map(configured_sparse_window_cap).collect();
        let view_caps = configured_view_window_caps();
        Self::reserve_runtime_with_caps(size, coherent, windows, &sparse_caps, &view_caps)
    }

    /// `for_runtime_windows` whose view windows have a D3D12 buffer of `view_cap` bytes each: a
    /// software adapter makes reserved buffers up to 4095 MiB, not a whole window's 4 GiB.
    #[cfg(test)]
    pub fn for_test_with_view_cap(size: usize, coherent: usize, windows: usize, view_cap: usize) -> Option<Uma> {
        Self::reserve_runtime_with_caps(size, coherent, windows, &[], &[view_cap; VIEW_WINDOWS])
    }

    fn reserve_runtime_with_caps(
        size: usize,
        coherent: usize,
        windows: usize,
        sparse_caps: &[usize],
        view_caps: &[usize],
    ) -> Option<Uma> {
        let coh_sizes = coherent_window_sizes(size, coherent, windows);
        let coh_wins = coh_sizes.len();
        let sparse_wins = (windows - coh_wins).min(MAX_RUNTIME_SPARSE_WINDOWS);
        let sparse_caps: Vec<usize> = (0..sparse_wins)
            .map(|k| sparse_caps.get(k).copied().unwrap_or(WINDOW).min(WINDOW))
            .collect();
        let all_full_sparse = sparse_caps.iter().all(|&c| c == WINDOW);
        let sparse_len = sparse_wins * WINDOW;
        let view_wins = view_windows(windows);
        let views_at = sparse_wins + coh_wins;
        let whole = view_wins > 0;
        if views_at + view_wins > windows {
            return None;
        }
        for slot in (windows..slot_limit(windows)).step_by(windows) {
            let base = slot << 32;
            let mut win_allocs = Vec::with_capacity(2 * sparse_wins + 2 * coh_wins + 2);
            let mut ok = true;
            if all_full_sparse {
                if !reserve_exactly(base, sparse_len, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) {
                    continue;
                }
                win_allocs.push(base);
            } else {
                for (k, &cap) in sparse_caps.iter().enumerate() {
                    let w_base = base + k * WINDOW;
                    if !reserve_exactly(w_base, cap, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) {
                        ok = false;
                        break;
                    }
                    win_allocs.push(w_base);
                    if cap < WINDOW {
                        if !reserve_exactly(w_base + cap, WINDOW - cap, MEM_RESERVE, PAGE_NOACCESS) {
                            ok = false;
                            break;
                        }
                        win_allocs.push(w_base + cap);
                    }
                }
                if !ok {
                    for p in win_allocs {
                        unsafe { VirtualFree(p as *mut std::ffi::c_void, 0, MEM_RELEASE) };
                    }
                    continue;
                }
            }
            for (c, &c_size) in coh_sizes.iter().enumerate() {
                let c_base = base + (sparse_wins + c) * WINDOW;
                if !reserve_exactly(c_base, c_size, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) {
                    ok = false;
                    break;
                }
                win_allocs.push(c_base);
                if whole && c_size < WINDOW {
                    if !reserve_exactly(c_base + c_size, WINDOW - c_size, MEM_RESERVE, PAGE_NOACCESS) {
                        ok = false;
                        break;
                    }
                    win_allocs.push(c_base + c_size);
                }
            }
            if ok && whole {
                // the view windows, then the rest of the aperture: one reservation each
                for (lo, hi) in [(views_at, views_at + view_wins), (views_at + view_wins, windows)] {
                    if lo == hi {
                        continue;
                    }
                    if !reserve_exactly(base + lo * WINDOW, (hi - lo) * WINDOW, MEM_RESERVE, PAGE_NOACCESS) {
                        ok = false;
                        break;
                    }
                    win_allocs.push(base + lo * WINDOW);
                }
            }
            if !ok {
                for p in win_allocs {
                    unsafe { VirtualFree(p as *mut std::ffi::c_void, 0, MEM_RELEASE) };
                }
                continue;
            }
            let mut inner = Inner::default();
            let mut kinds = vec![WindowKind::None; windows];
            for (k, &cap) in sparse_caps.iter().enumerate() {
                kinds[k] = WindowKind::Sparse(cap);
            }
            for (c, &c_size) in coh_sizes.iter().enumerate() {
                let k = sparse_wins + c;
                inner.free.insert(k * WINDOW, c_size);
                kinds[k] = WindowKind::Committed(c_size);
            }
            for (i, kind) in kinds[views_at..views_at + view_wins].iter_mut().enumerate() {
                *kind = WindowKind::View(view_caps.get(i).copied().unwrap_or(WINDOW).clamp(GRAIN, WINDOW));
            }
            let mut sparse_free: (BTreeMap<usize, usize>, BTreeMap<usize, usize>) = Default::default();
            if all_full_sparse {
                sparse_free.0.insert(base, sparse_len);
            } else {
                // Disjoint per-window ranges: cross-window reservations refuse cleanly instead
                // of straddling a PAGE_NOACCESS tail gap.
                for (k, &cap) in sparse_caps.iter().enumerate() {
                    sparse_free.0.insert(base + k * WINDOW, cap);
                }
            }
            let mut views: (BTreeMap<usize, usize>, BTreeMap<usize, usize>) = Default::default();
            if view_wins > 0 {
                views.0.insert(base + views_at * WINDOW, view_wins * WINDOW);
            }
            let u = Uma {
                base,
                kinds,
                win_allocs,
                inner: Mutex::new(inner),
                sparse_free: Mutex::new(sparse_free),
                views: Mutex::new(views),
                shadowed: AtomicBool::new(false),
                pool: Mutex::new((0, 0, Vec::new())),
                driver: Default::default(),
            };
            u.reserve_pool(POOL);
            return Some(u);
        }
        None
    }

    /// The windows after the committed ones as one write-watched reservation (sparse windows).
    fn reserve_sparse_windows(&mut self) {
        let committed = self.windows();
        if committed >= self.kinds.len() {
            return;
        }
        let start = self.base + committed * WINDOW;
        let len = (self.kinds.len() - committed) * WINDOW;
        let p = unsafe { VirtualAlloc(start as *const std::ffi::c_void, len, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) };
        if p as usize == start {
            self.kinds[committed..].fill(WindowKind::Sparse(WINDOW));
            self.win_allocs.push(start);
            self.sparse_free.lock().unwrap().0.insert(start, len);
        } else if !p.is_null() {
            unsafe { VirtualFree(p, 0, MEM_RELEASE) };
        }
    }

    /// The range of sparse window 0 kept for 32-bit descriptor heaps (`sparse_alloc_in(0)`):
    /// after the window's first 64 KiB, which stay unused (a console address of 0 reads as
    /// null). The title's memory never takes it, and it sits at the start of the window so the
    /// title still gets one contiguous range of 11.5 GiB: game C reserves 8 GiB + 4 MiB first
    /// thing, more than windows 1..2 hold, and with the range at the top of window 0 that
    /// reservation took all of it – no descriptor heap could be made, every frame was black.
    fn desc_range(&self) -> Option<(usize, usize)> {
        self.is_sparse_window(0).then(|| (self.base + GRAIN, self.base + GRAIN + DESC_HEADROOM))
    }

    /// The first sparse address the title's memory may use (after `desc_range`).
    fn title_sparse_start(&self) -> usize {
        self.desc_range().map_or(self.base, |(_, end)| end)
    }

    /// The end of the last sparse window: reservations and allocations in the sparse windows
    /// stay below it, never in the view windows (a CPU view of 24 GiB there would be tiled
    /// video memory again).
    fn sparse_end(&self) -> usize {
        self.kinds
            .iter()
            .enumerate()
            .rev()
            .find_map(|(k, w)| match *w {
                WindowKind::Sparse(s) => Some(self.base + k * WINDOW + s),
                _ => None,
            })
            .unwrap_or(self.base)
    }

    /// Whether window `k` is a sparse VRAM window.
    pub fn is_sparse_window(&self, k: usize) -> bool {
        self.kinds.get(k).is_some_and(|w| matches!(w, WindowKind::Sparse(_)))
    }

    /// Whether window `k` is a committed coherent window.
    pub fn is_committed_window(&self, k: usize) -> bool {
        self.kinds.get(k).is_some_and(|w| matches!(w, WindowKind::Committed(_)))
    }

    /// Whether window `k` is a view window (GPU views of the title's CPU memory, `view_reserve`).
    pub fn is_view_window(&self, k: usize) -> bool {
        self.kinds.get(k).is_some_and(|w| matches!(w, WindowKind::View(_)))
    }

    /// Whether `p` is in a view window, reserved for a GPU view or not. Not memory the CPU can
    /// touch: `contains`, `is_sparse` and `is_committed` are false there.
    pub fn is_view(&self, p: usize) -> bool {
        self.window_of(p).is_some_and(|k| self.is_view_window(k))
    }

    /// Address space for a GPU view of `size` bytes in the view windows, starting at a window's
    /// start (so a view of 24 GiB fits the 6 windows whole). None: no view windows (layouts
    /// below 16 windows), or no room left.
    pub fn view_reserve(&self, size: usize) -> Option<usize> {
        let lo = self.kinds.iter().position(|w| matches!(w, WindowKind::View(_)))?;
        let hi = self.kinds.iter().rposition(|w| matches!(w, WindowKind::View(_)))? + 1;
        let size = size.max(1).checked_next_multiple_of(GRAIN)?;
        let out = take_sparse_in(&mut self.views.lock().unwrap(), self.base + lo * WINDOW, self.base + hi * WINDOW, size, WINDOW, false);
        if out.is_none() {
            crate::xlog_warn!("UMA: view_reserve({} MiB) failed (no contiguous room in view windows)", size >> 20);
        }
        out
    }

    /// The bytes of the view reservation starting at `p` (it is gone after this).
    pub fn view_release(&self, p: usize) -> Option<usize> {
        give_back(&mut self.views.lock().unwrap(), p)
    }

    /// The view reservation holding `p`: (start, bytes).
    pub fn view_reservation(&self, p: usize) -> Option<(usize, usize)> {
        reservation_at(&self.views.lock().unwrap(), p)
    }

    /// Whether this Uma has any sparse VRAM windows.
    pub fn has_sparse(&self) -> bool {
        self.kinds.iter().any(|w| matches!(w, WindowKind::Sparse(_)))
    }

    /// Windows translated shaders address (`mem`, `mem1` …): full configured aperture for
    /// sparse runtime layouts (keeping shader cache keys aligned with `UCL_UMA_WINDOWS=8|16`
    /// even when trailing slots are unallocated), or highest active window + 1 otherwise.
    pub fn shader_windows(&self) -> usize {
        if self.has_sparse() {
            self.kinds.len()
        } else {
            self.kinds.iter().rposition(|w| !matches!(w, WindowKind::None)).map_or(0, |i| i + 1)
        }
    }

    /// Whether `p` is in a sparse window.
    pub fn is_sparse(&self, p: usize) -> bool {
        self.window_of(p).is_some_and(|k| self.is_sparse_window(k))
    }

    /// Whether `p` is in a committed window.
    pub fn is_committed(&self, p: usize) -> bool {
        self.window_of(p).is_some_and(|k| self.is_committed_window(k))
    }

    /// Window `k` is a driver heap now (`hle::d3d12x::uma_driver`).
    pub fn set_driver_window(&self, k: usize) {
        self.driver.fetch_or(1 << k, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether window `k` is a driver heap (`set_driver_window`).
    pub fn is_driver_window(&self, k: usize) -> bool {
        k < 32 && self.driver.load(std::sync::atomic::Ordering::Relaxed) & (1 << k) != 0
    }

    /// Whether `[p, p + len)` lies in a committed coherent window – memory that is committed and
    /// read-write as a whole, so it needs no `VirtualQuery` (which walks a region to its end to
    /// size it: on a 4 GiB window ~40 ms a call, a retail game's DirectStorage requests crawled).
    pub fn in_committed_window(&self, p: usize, len: usize) -> bool {
        len > 0 && self.is_committed(p) && p.checked_add(len - 1).is_some_and(|e| self.window_of(e) == self.window_of(p))
    }

    /// The GPU could not open the committed windows as heaps (`OpenExistingHeapFromAddress`
    /// not implemented: D3DMetal): each has a buffer in video memory instead, a copy that
    /// `d3d12x::sparse` keeps in step like a sparse window's tiles.
    pub fn set_shadowed(&self) {
        self.shadowed.store(true, Ordering::Release);
    }

    pub fn shadowed(&self) -> bool {
        self.shadowed.load(Ordering::Acquire)
    }

    /// Whether the GPU works on a copy of the memory at `p` (a sparse window, or a committed
    /// one that is shadowed): what the GPU writes there the CPU sees only after a readback.
    pub fn is_gpu_copy(&self, p: usize) -> bool {
        self.is_sparse(p) || (self.shadowed() && self.is_committed(p))
    }

    /// Address space for a title reservation of `size` bytes in the sparse windows (64 KiB
    /// aligned, first fit; not committed). Prefers windows 1+ so window 0 stays uncluttered for
    /// small allocations, keeping reservations of at most one window (`size <= WINDOW`) inside a
    /// single window when one has room before falling back to cross-window placement or all of the
    /// title's sparse space (never `desc_range`).
    pub fn sparse_reserve(&self, size: usize) -> Option<usize> {
        if !self.has_sparse() {
            return None;
        }
        let size = size.max(1).checked_next_multiple_of(GRAIN)?;
        let mut g = self.sparse_free.lock().unwrap();
        let end = self.sparse_end();
        let lo = self.title_sparse_start();
        let above_0 = (self.base + WINDOW).max(lo);
        let single = if size <= WINDOW { take_sparse_in(&mut g, above_0, end, size, GRAIN, true) } else { None };
        let out = single
            .or_else(|| take_sparse_in(&mut g, above_0, end, size, GRAIN, false))
            .or_else(|| take_sparse_in(&mut g, lo, end, size, GRAIN, false));
        if out.is_none() {
            crate::xlog_warn!(
                "UMA: sparse_reserve({} MiB) failed (capped={}; falling back to plain memory)",
                size >> 20,
                self.has_capped_sparse_window()
            );
        }
        out
    }

    /// Reserve an aligned range strictly inside sparse window `k` (window 0: 32-bit descriptor
    /// heaps, from `desc_range` first, then whatever of the window is free). Returns
    /// `(address, rounded_size)`.
    pub fn sparse_alloc_in(&self, k: usize, size: usize, align: usize) -> Option<(usize, usize)> {
        if !self.is_sparse_window(k) {
            return None;
        }
        let size = (size.max(1) + GRAIN - 1) & !(GRAIN - 1);
        let align = align.max(GRAIN).next_power_of_two();
        let (w_start, w_len) = self.window(k);
        let mut g = self.sparse_free.lock().unwrap();
        let desc = if k == 0 { self.desc_range() } else { None };
        if let Some((lo, hi)) = desc {
            if let Some(at) = take_sparse_in(&mut g, lo, hi, size, align, true) {
                return Some((at, size));
            }
        }
        let lo = desc.map_or(w_start, |(lo, _)| lo);
        let out = take_sparse_in(&mut g, lo, w_start + w_len, size, align, true).map(|at| (at, size));
        if out.is_none() && k == 0 {
            crate::xlog_warn!("UMA: sparse_alloc_in(0, {} KiB) failed (w0 cap {} MiB)", size >> 10, w_len >> 20);
        }
        out
    }

    /// Whether any sparse window is capped below 4 GiB.
    fn has_capped_sparse_window(&self) -> bool {
        self.kinds.iter().any(|w| matches!(w, WindowKind::Sparse(s) if *s < WINDOW))
    }

    /// Reserve an aligned range in the sparse windows that never straddles a 4 GiB window
    /// boundary (when `size <= WINDOW`): window 0 first, then windows 1+, never `desc_range`.
    /// Returns `(address, rounded_size)`.
    pub fn sparse_alloc(&self, size: usize, align: usize) -> Option<(usize, usize)> {
        if !self.has_sparse() {
            return None;
        }
        let size = size.max(1).checked_next_multiple_of(GRAIN)?;
        let align = align.max(GRAIN).checked_next_power_of_two()?;
        let mut g = self.sparse_free.lock().unwrap();
        let end = self.sparse_end();
        let lo = self.title_sparse_start();
        let above_0 = (self.base + WINDOW).max(lo);
        let out = if size <= WINDOW {
            if self.is_sparse_window(0) {
                let w0_end = self.base + self.window(0).1;
                if let Some(at) = take_sparse_in(&mut g, lo, w0_end, size, align, true) {
                    return Some((at, size));
                }
            }
            take_sparse_in(&mut g, above_0, end, size, align, true).map(|at| (at, size))
        } else {
            take_sparse_in(&mut g, above_0, end, size, align, false)
                .or_else(|| take_sparse_in(&mut g, lo, end, size, align, false))
                .map(|at| (at, size))
        };
        if out.is_none() && self.has_capped_sparse_window() {
            crate::xlog_warn!(
                "UMA: sparse_alloc({} MiB, align {} KiB) failed under capped sparse windows",
                size >> 20,
                align >> 10
            );
        }
        out
    }

    /// `sparse_alloc` for memory shaders never address with 32 bits: windows 1+ first (as
    /// `sparse_reserve`), window 0 only when they have no room – it stands for the console's low
    /// 4 GiB, where a title's own descriptor heaps must lie (`console_heap::title_memory`).
    /// Above a window the same as `sparse_alloc`.
    pub fn sparse_alloc_above(&self, size: usize, align: usize) -> Option<(usize, usize)> {
        if size <= WINDOW && self.has_sparse() {
            let size = size.max(1).checked_next_multiple_of(GRAIN)?;
            let align = align.max(GRAIN).checked_next_power_of_two()?;
            let above_0 = (self.base + WINDOW).max(self.title_sparse_start());
            if let Some(at) = take_sparse_in(&mut self.sparse_free.lock().unwrap(), above_0, self.sparse_end(), size, align, true) {
                return Some((at, size));
            }
        }
        self.sparse_alloc(size, align)
    }

    /// Diagnostic: the free bytes of sparse window `k` the title may take (not `desc_range`), in
    /// all and the largest run.
    pub fn sparse_free_in(&self, k: usize) -> (usize, usize) {
        let (start, len) = self.window(k);
        let hi = start + len;
        let lo = if k == 0 { start.max(self.title_sparse_start()) } else { start };
        let g = self.sparse_free.lock().unwrap();
        let runs = g.0.iter().map(|(&o, &l)| (o.max(lo), (o + l).min(hi))).filter(|&(a, e)| a < e).map(|(a, e)| e - a);
        runs.fold((0, 0), |(all, big), n| (all + n, big.max(n)))
    }

    /// The bytes of the sparse reservation starting at `p` (it is gone after this).
    pub fn sparse_release(&self, p: usize) -> Option<usize> {
        give_back(&mut self.sparse_free.lock().unwrap(), p)
    }

    /// The sparse reservation holding `p`: (start, bytes).
    pub fn sparse_reservation(&self, p: usize) -> Option<(usize, usize)> {
        reservation_at(&self.sparse_free.lock().unwrap(), p)
    }

    /// Bytes currently reserved/allocated in sparse windows.
    pub fn sparse_used(&self) -> usize {
        self.sparse_free.lock().unwrap().1.values().sum()
    }

    /// `windows` committed windows of `size` bytes each.
    pub fn with_windows(windows: usize, size: usize) -> Option<Uma> {
        let size = ((size + GRAIN - 1) & !(GRAIN - 1)).clamp(GRAIN, MAX_SIZE);
        let windows = windows.clamp(1, MAX_HEAP_WINDOWS);
        let aperture = windows.next_power_of_two().max(MAX_WINDOWS);
        for slot in (aperture..slot_limit(aperture)).step_by(aperture) {
            let base = slot << 32;
            let mut got = Vec::new();
            for k in 0..windows {
                let want = base + k * WINDOW;
                // write-watched: textures the title keeps here are uploaded again after CPU writes
                let p = unsafe { VirtualAlloc(want as *const std::ffi::c_void, size, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
                if p.is_null() {
                    break;
                }
                got.push(p);
            }
            if got.len() == windows {
                let mut inner = Inner::default();
                let mut kinds = vec![WindowKind::None; aperture];
                let mut win_allocs = Vec::with_capacity(windows + 1);
                for k in 0..windows {
                    inner.free.insert(k * WINDOW, size);
                    kinds[k] = WindowKind::Committed(size);
                    win_allocs.push(got[k] as usize);
                }
                return Some(Uma {
                    base,
                    kinds,
                    win_allocs,
                    inner: Mutex::new(inner),
                    sparse_free: Mutex::new(Default::default()),
                    views: Mutex::new(Default::default()),
                    shadowed: AtomicBool::new(false),
                    pool: Mutex::new((0, 0, Vec::new())),
                    driver: Default::default(),
                });
            }
            for p in got {
                unsafe { VirtualFree(p, 0, MEM_RELEASE) };
            }
        }
        None
    }

    pub fn base(&self) -> usize {
        self.base
    }

    /// (address, bytes) of the whole region: every window, committed, sparse or view.
    pub fn span(&self) -> (usize, usize) {
        (self.base, self.kinds.len() * WINDOW)
    }

    /// usable bytes across all committed windows
    pub fn size(&self) -> usize {
        self.kinds
            .iter()
            .map(|w| match *w {
                WindowKind::Committed(s) => s,
                _ => 0,
            })
            .sum()
    }

    /// number of committed windows
    pub fn windows(&self) -> usize {
        self.kinds.iter().filter(|w| matches!(w, WindowKind::Committed(_))).count()
    }

    /// `(base, size)` of every committed coherent window.
    pub fn committed_ranges(&self) -> Vec<(usize, usize)> {
        self.kinds
            .iter()
            .enumerate()
            .filter_map(|(k, &w)| match w {
                WindowKind::Committed(s) if s > 0 => Some((self.base + k * WINDOW, s)),
                _ => None,
            })
            .collect()
    }

    /// `(base, size)` of every sparse window.
    pub fn sparse_window_ranges(&self) -> Vec<(usize, usize)> {
        self.kinds
            .iter()
            .enumerate()
            .filter_map(|(k, &w)| match w {
                WindowKind::Sparse(s) if s > 0 => Some((self.base + k * WINDOW, s)),
                _ => None,
            })
            .collect()
    }

    /// (address, virtual bytes) of window `k` (a view window keeps its full 4 GiB virtual span
    /// for `view_reserve` / `is_view`; use `buffer_size(k)` for the D3D12 backing buffer size).
    pub fn window(&self, k: usize) -> (usize, usize) {
        let len = match self.kinds.get(k).copied().unwrap_or(WindowKind::None) {
            WindowKind::Committed(s) | WindowKind::Sparse(s) => s,
            WindowKind::View(_) => WINDOW,
            WindowKind::None => 0,
        };
        (self.base + k * WINDOW, len)
    }

    /// D3D12 backing buffer / UAV size in bytes for window `k` (`<= WINDOW`). Matches `window(k).1`
    /// for committed and sparse windows, and returns the per-window buffer cap for `View` windows.
    pub fn buffer_size(&self, k: usize) -> usize {
        match self.kinds.get(k).copied().unwrap_or(WindowKind::None) {
            WindowKind::Committed(s) | WindowKind::Sparse(s) | WindowKind::View(s) => s,
            WindowKind::None => 0,
        }
    }

    /// Underlying write-watched `VirtualAlloc` regions `(base, size)` for `GetWriteWatch`:
    /// contiguous full-size sparse windows belong to a single reservation, while shrunk sparse
    /// windows and committed windows are each their own allocation (view windows are not
    /// write-watched: the CPU never writes there).
    pub fn watch_regions(&self) -> Vec<(usize, usize)> {
        let all_full_sparse = self.kinds.iter().all(|w| !matches!(w, WindowKind::Sparse(s) if *s < WINDOW));
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(self.kinds.len());
        let mut k = 0;
        while k < self.kinds.len() {
            match self.kinds[k] {
                WindowKind::None | WindowKind::View(_) => k += 1,
                WindowKind::Committed(s) => {
                    if let Some(segs) = driver_watch_segments(k) {
                        out.extend(segs);
                    } else {
                        out.push((self.base + k * WINDOW, s));
                    }
                    k += 1;
                }
                WindowKind::Sparse(s) => {
                    if all_full_sparse {
                        let start = self.base + k * WINDOW;
                        let mut len = 0usize;
                        while k < self.kinds.len() && matches!(self.kinds[k], WindowKind::Sparse(WINDOW)) {
                            len += WINDOW;
                            k += 1;
                        }
                        out.push((start, len));
                    } else {
                        out.push((self.base + k * WINDOW, s));
                        k += 1;
                    }
                }
            }
        }
        out
    }

    pub fn window_of(&self, p: usize) -> Option<usize> {
        let k = p.checked_sub(self.base)? / WINDOW;
        let (start, len) = self.window(k);
        (k < self.kinds.len() && len > 0 && p - start < len).then_some(k)
    }

    /// Whether `p` is unified memory the CPU can address (a committed or sparse window; never
    /// a view window, which only the GPU reaches).
    pub fn contains(&self, p: usize) -> bool {
        self.window_of(p).is_some_and(|k| !self.is_view_window(k))
    }

    /// Whether `p` is memory the title has here: a block handed out in a committed window, or
    /// one of its reservations in a sparse or view window. The windows' ranges are wide (4 GiB
    /// each) and a PC resource's GPU address can fall in one by number – that address is not
    /// the window's memory (a title's dynamic vertex buffer, a PC upload buffer, was read from
    /// an empty sparse window: nothing drew).
    pub fn is_title_address(&self, p: usize) -> bool {
        if self.is_sparse(p) {
            return self.sparse_reservation(p).is_some();
        }
        if self.is_view(p) {
            return self.view_reservation(p).is_some();
        }
        if !self.is_committed(p) {
            return false;
        }
        let off = p - self.base;
        let g = self.inner.lock().unwrap();
        g.used.range(..=off).next_back().is_some_and(|(&o, &l)| off < o + l)
    }

    /// Zeroed block of `size` bytes aligned to `align` (at least 64 KiB), first fit (window 0
    /// first).
    #[track_caller]
    pub fn alloc(&self, size: usize, align: usize) -> Option<*mut u8> {
        self.alloc_where(size, align, None, true)
    }

    /// `alloc` for reserved address space: not zeroed (a large reservation is not touched –
    /// what the title commits or maps there it writes; never-used memory is zero anyway).
    #[track_caller]
    pub fn reserve(&self, size: usize, align: usize) -> Option<*mut u8> {
        self.alloc_where(size, align, None, false)
    }

    /// `alloc` inside window `k` (memory the console addresses with 32 bits, e.g. descriptor
    /// heaps: window 0).
    #[track_caller]
    pub fn alloc_in(&self, k: usize, size: usize, align: usize) -> Option<*mut u8> {
        self.alloc_where(size, align, Some(k), true)
    }

    /// `UCL_TRACE_MEM`: each committed-window allocation of 1 MB or more and each one that
    /// fails, with the UCL code that asked for it (what fills the window).
    #[track_caller]
    fn trace(&self, size: usize, got: Option<usize>, used: usize) {
        let at = std::panic::Location::caller();
        match got {
            Some(p) => crate::xlog_info!("UMA: {} KB at {p:#x} for {}:{} ({} MB used)", size >> 10, at.file(), at.line(), used >> 20),
            None => crate::xlog_info!("UMA: {} KB for {}:{} – no room ({} MB used)", size >> 10, at.file(), at.line(), used >> 20),
        }
    }

    fn tracing() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("UCL_TRACE_MEM").is_some())
    }

    #[track_caller]
    fn alloc_where(&self, size: usize, align: usize, window: Option<usize>, zero: bool) -> Option<*mut u8> {
        let size = size.max(1).checked_next_multiple_of(GRAIN)?;
        let align = align.max(GRAIN).checked_next_power_of_two()?;
        let mut g = self.inner.lock().unwrap();
        let found = g.free.iter().filter(|(&o, _)| window.is_none_or(|k| o / WINDOW == k)).find_map(|(&o, &l)| {
            let at = self.base.checked_add(o)?.checked_next_multiple_of(align)? - self.base;
            (at.checked_add(size).is_some_and(|end| end <= o + l)).then_some((o, l, at))
        });
        let Some((start, len, at)) = found else {
            if Self::tracing() {
                let used = g.used.values().sum();
                drop(g);
                self.trace(size, None, used);
            }
            return None;
        };
        g.free.remove(&start);
        if at > start {
            g.free.insert(start, at - start);
        }
        if at + size < start + len {
            g.free.insert(at + size, start + len - at - size);
        }
        g.used.insert(at, size);
        g.used_bytes = g.used_bytes.saturating_add(size);
        g.peak_used_bytes = g.peak_used_bytes.max(g.used_bytes);
        let used = if Self::tracing() && size >= 1 << 20 { Some(g.used_bytes) } else { None };
        drop(g);
        let p = (self.base + at) as *mut u8;
        if let Some(used) = used {
            self.trace(size, Some(p as usize), used);
        }
        if zero {
            unsafe { crate::hle::kernelx::window_use::zero(p, size) };
        }
        Some(p)
    }

    /// The block from `alloc` that `p` lies in (address, bytes).
    pub fn block_of(&self, p: usize) -> Option<(usize, usize)> {
        let off = p.checked_sub(self.base)?;
        let g = self.inner.lock().unwrap();
        let (&o, &l) = g.used.range(..=off).next_back()?;
        (off < o + l).then_some((self.base + o, l))
    }

    /// The bytes of the block from `alloc` at `p` (None: not one of ours).
    pub fn block_len(&self, p: usize) -> Option<usize> {
        if !self.is_committed(p) {
            return None;
        }
        {
            let g = self.pool.lock().unwrap();
            if p >= g.0 && p < g.1 {
                return Some(ARENA_BLOCK);
            }
        }
        self.inner.lock().unwrap().used.get(&(p - self.base)).copied()
    }

    /// Release a block from `alloc` (false: not one of ours).
    pub fn free(&self, p: usize) -> bool {
        if !self.is_committed(p) {
            return false;
        }
        {
            // a block of UCL's pool goes back to the pool
            let mut g = self.pool.lock().unwrap();
            if p >= g.0 && p < g.1 {
                g.2.push(p);
                return true;
            }
        }
        let mut g = self.inner.lock().unwrap();
        let off = p - self.base;
        let Some(orig) = g.used.remove(&off) else { return false };
        g.used_bytes = g.used_bytes.saturating_sub(orig);
        crate::hle::kernelx::window_use::gone(p, orig);
        let (mut start, mut len) = (off, orig);
        // merge with the free neighbours
        if let Some((&o, &l)) = g.free.range(..off).next_back() {
            if o + l == off {
                g.free.remove(&o);
                start = o;
                len += l;
            }
        }
        if let Some(l) = g.free.remove(&(off + orig)) {
            len += l;
        }
        g.free.insert(start, len);
        true
    }

    /// Bytes handed out.
    pub fn used(&self) -> usize {
        self.inner.lock().unwrap().used_bytes
    }

    /// Current and lifetime high-water mark bytes handed out across committed UMA windows.
    pub fn used_and_peak(&self) -> (usize, usize) {
        let g = self.inner.lock().unwrap();
        (g.used_bytes, g.peak_used_bytes)
    }
}

impl Drop for Uma {
    fn drop(&mut self) {
        for &p in &self.win_allocs {
            unsafe {
                VirtualFree(p as *mut std::ffi::c_void, 0, MEM_RELEASE);
            }
        }
    }
}

/// Small pieces of committed unified memory for UCL's own per-draw data (argument tables,
/// user SGPRs): a block of `ARENA_BLOCK` bytes cut into aligned pieces, a new block when one
/// is used up. `Uma::alloc` hands out whole 64 KiB grains – three of those per draw filled
/// 2 GB within seconds in a scene of thousands of draws (game A's world), and the draws
/// that found no room were skipped (the world flickered). The blocks go to `blocks`; their
/// owner frees them when the GPU is done (a command allocator's reset) and starts a fresh
/// arena.
#[derive(Default)]
pub struct Arena {
    at: usize,
    end: usize,
}

/// block size of an `Arena`
pub const ARENA_BLOCK: usize = 4 * GRAIN;

impl Arena {
    /// `n` bytes at an `align`-aligned address in committed unified memory (not zeroed), or
    /// None when committed unified memory is full.
    pub fn take(&mut self, u: &Uma, n: usize, align: usize, blocks: &mut Vec<usize>) -> Option<*mut u8> {
        let align = align.max(16).next_power_of_two();
        let n = n.max(1);
        let at = (self.at + align - 1) & !(align - 1);
        if self.at != 0 && at + n <= self.end {
            self.at = at + n;
            return Some(at as *mut u8);
        }
        if n > ARENA_BLOCK / 2 {
            // a large piece: a block of its own (the current one stays in use)
            let p = u.alloc(n, align)?;
            blocks.push(p as usize);
            return Some(p);
        }
        // UCL's pool first, then any free part of committed unified memory
        let p = match u.pool_block() {
            Some(p) => p,
            None => u.alloc(ARENA_BLOCK, GRAIN)? as usize,
        };
        blocks.push(p);
        self.at = p + n;
        self.end = p + ARENA_BLOCK;
        Some(p as *mut u8)
    }
}

static GLOBAL: OnceLock<Option<Uma>> = OnceLock::new();

/// The region, if a caller has already initialized it. Observability must not allocate it.
pub fn existing() -> Option<&'static Uma> {
    GLOBAL.get().and_then(Option::as_ref)
}

/// A process that holds no title memory (a shader preparation worker): `get` is None from here
/// on, and nothing is reserved or committed for it (a run's region commits its coherent window).
/// Before any `get`.
pub fn leave_out() {
    let _ = GLOBAL.set(None);
}

/// The title's graphics memory UCL places in the coherent window (`note_coherent_need`) is
/// known only once it asks for it, and the window is committed when it is made: its size is
/// what the title put in it in its last run (`<data>/cache/uma_coherent*.txt`) and UCL's own
/// 512 MB, at most a window. `UCL_COHERENT_MB` chooses it.
///
/// Which of the title's GPU heaps go there is `UCL_COHERENT_HEAPS`'s
/// (`kernelx::coherent_heaps_route`), so a size is kept for each setting, in a file of its own
/// (`coherent_file_name`, and per console): a size measured with every heap in the window does not apply to a
/// run that sends them to the sparse windows. A retail title's 4582 MB of heaps, stored once,
/// made windows of 4095 + 998 MB in runs that put at most 105 MB in them, each shadowed by as
/// much video memory with `UCL_UMA_SHADOW=1`.
fn coherent_file(route: &str) -> std::path::PathBuf {
    let cfg = crate::state::config();
    crate::state::data_dir()
        .join("cache")
        .join(coherent_file_name_for_budget(route, cfg.is_series_s(), cfg.title_memory_mb))
}

/// The file in `<data>/cache` that keeps the coherent window's size for `route`, one number:
/// `uma_coherent.txt` for every heap in the window, the file and format builds before the
/// per-setting sizes read and write in the same data folder (a text they cannot parse gave them
/// a 512 MB window, too small for a retail title's heaps), and `uma_coherent_<setting>.txt`
/// (`:` as `_`) for the other settings, which those builds never read.
/// The Series S profile has files of its own (`_lockhart` before `.txt`):
/// a title makes smaller heaps there (a retail game 2.9 GB for 4.5), and the Series X size kept
/// in the same data folder committed a window it never filled.
fn coherent_file_name(route: &str, series_s: bool) -> String {
    let device = if series_s { "_lockhart" } else { "" };
    if route == ALL_HEAPS {
        return format!("uma_coherent{device}.txt");
    }
    format!("uma_coherent_{}{device}.txt", route.replace(':', "_"))
}

/// Variant of `coherent_file_name` scoped to reduced custom `title_memory_mb` budgets so lowering
/// a title's memory ceiling (e.g. 4096 MiB on unified-memory hosts) does not inherit an oversized
/// coherent-window measurement from a higher-budget run.
fn coherent_file_name_for_budget(route: &str, series_s: bool, title_memory_mb: u64) -> String {
    let standard_floor = if series_s { 6_144 } else { 13_824 };
    if title_memory_mb == 0 || title_memory_mb >= standard_floor {
        return coherent_file_name(route, series_s);
    }
    let device = if series_s { "_lockhart" } else { "" };
    if route == ALL_HEAPS {
        return format!("uma_coherent{device}_{title_memory_mb}m.txt");
    }
    format!("uma_coherent_{}{device}_{title_memory_mb}m.txt", route.replace(':', "_"))
}

/// The setting of `UCL_COHERENT_HEAPS` that puts every GPU heap in the coherent window (none),
/// as `kernelx::coherent_heaps_route` names it.
pub const ALL_HEAPS: &str = "all";

/// The bytes a `coherent_file` keeps (0: none), read as builds before read `uma_coherent.txt`.
fn stored_need(text: &str) -> usize {
    text.trim().parse::<usize>().unwrap_or(0)
}

/// Machines with less RAM than this get an automatic coherent-window cap.
const AUTO_CAP_BELOW_RAM: u64 = 24 << 30;

/// The coherent window is GPU-visible system memory: Windows keeps all of it resident as
/// non-local video memory, outside the paging file. On a 16 GB machine running a retail title,
/// the 4 GB window was most of the 4.8-5.3 GB of shared GPU memory, and available RAM fell to
/// 0.02-0.16 GB. With the window at 2 GB, shared memory averaged 2.5-3.2 GB and average
/// available RAM went from ~1.6 to 2.6-3.2 GB, with the runs no shorter. Below
/// `AUTO_CAP_BELOW_RAM`, the window is at most an eighth of the RAM, at least 1 GiB.
/// `UCL_COHERENT_MB` still sets the size; `UCL_COHERENT_AUTO_CAP=0` turns the cap off.
fn auto_coherent_cap_for(total_ram: Option<u64>, wine: bool) -> Option<usize> {
    if std::env::var("UCL_COHERENT_AUTO_CAP").is_ok_and(|v| v.trim() == "0") {
        return None;
    }
    let ram = total_ram?;
    if ram >= AUTO_CAP_BELOW_RAM {
        return None;
    }
    if wine {
        // Unified-memory Wine hosts (such as PS5) import the coherent window zero-copy via
        // OpenExistingHeapFromAddress (1x physical memory), whereas spilling title GPU heaps to
        // sparse VRAM + video-memory arenas duplicates them (2x physical memory). Allow up to
        // one-third of RAM (capped at one 4 GiB window), still sized on demand by uma_coherent*.txt.
        Some(((ram / 3).min(MAX_SIZE as u64).max(1 << 30)) as usize)
    } else {
        Some(((ram / 8).max(1 << 30)) as usize)
    }
}

fn auto_coherent_cap(total_ram: Option<u64>) -> Option<usize> {
    auto_coherent_cap_for(total_ram, crate::util::under_wine())
}

fn total_physical() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullTotalPhys)
}

/// Headroom added above a recorded title GPU-heap need (`uma_coherent*.txt`) on unified-memory
/// Wine hosts: still comfortably covers UCL's own coherent allocations plus `kernelx`'s 96 MiB
/// keep margin while reclaiming 256 MiB of idle committed memory compared to `RUNTIME_COMMITTED_CAP`.
const WINE_COHERENT_HEADROOM: usize = 256 << 20;

const fn coherent_headroom_for(under_wine: bool) -> usize {
    if under_wine { WINE_COHERENT_HEADROOM } else { RUNTIME_COMMITTED_CAP }
}

fn resolve_coherent_hint_for(
    cap: usize,
    title: usize,
    min_floor: usize,
    free_commit: usize,
    commit_need: usize,
    under_wine: bool,
) -> (usize, bool) {
    let headroom = coherent_headroom_for(under_wine);
    let floor = headroom.max(min_floor);
    if title > 0 && free_commit < commit_need {
        return (floor.min(cap), true);
    }
    ((title + headroom).max(floor).min(cap), false)
}

#[cfg(test)]
fn resolve_coherent_hint(
    cap: usize,
    title: usize,
    min_floor: usize,
    free_commit: usize,
    commit_need: usize,
) -> (usize, bool) {
    resolve_coherent_hint_for(cap, title, min_floor, free_commit, commit_need, false)
}

/// Bytes the coherent window(s) are made with for a runtime layout of `windows` windows.
pub fn coherent_hint_for(windows: usize) -> usize {
    let cap = max_coherent_bytes(windows);
    if let Some(mb) = std::env::var("UCL_COHERENT_MB").ok().and_then(|v| v.parse::<usize>().ok()) {
        return (mb << 20).clamp(GRAIN, cap);
    }
    let cap = auto_coherent_cap(total_physical()).map_or(cap, |c| c.clamp(GRAIN, cap));
    let min_floor = std::env::var("UCL_COHERENT_MIN_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(0, |mb| mb << 20);
    let route = crate::hle::kernelx::coherent_heaps_route();
    let title = std::fs::read_to_string(coherent_file(&route)).map_or(0, |s| stored_need(&s));
    // only with the commit for all of it: the title's ~13 GB, video memory for its render targets
    // and textures (WDDM charges commit for each video-memory allocation too) and the window
    // itself – a retail game took ~18 GB; with less free it runs without (its GPU heaps outside
    // unified memory: no image) rather than taking the system's commit
    let under_wine = crate::util::under_wine();
    let commit_need = if under_wine {
        title.saturating_add(2 << 30)
    } else {
        NEEDS_FOR_COHERENT_HEAPS
    };
    let avail = free_commit();
    let (chosen, low_commit) = resolve_coherent_hint_for(cap, title, min_floor, avail, commit_need, under_wine);
    if low_commit {
        crate::xlog_warn!(
            "UMA: {} MB of commit free, under {} MB: the title's GPU heaps stay outside unified memory (a larger page file gives them the coherent window)",
            avail >> 20,
            commit_need >> 20
        );
    }
    chosen
}

/// Bytes the coherent window is made with (legacy 4-window cap).
pub fn coherent_hint() -> usize {
    coherent_hint_for(MAX_WINDOWS)
}

/// Commit free before the title starts for its GPU heaps to go to the coherent window.
const NEEDS_FOR_COHERENT_HEAPS: usize = 17 << 30;

fn free_commit() -> usize {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return usize::MAX;
    }
    m.ullAvailPageFile as usize
}

/// bytes of graphics memory the title asked the coherent window for in this run
static NOTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// `coherent_file` is read and written under it
static COHERENT_FILE: Mutex<()> = Mutex::new(());
/// A run this long has made its GPU heaps (a retail title made all of them in its first 7 s):
/// what it put in the coherent window by then may lower the stored size (`settled_need`). A run
/// that ends sooner only ever grows it: one cut short before its heaps would leave the next
/// run's window too small for them.
const SETTLED: std::time::Duration = std::time::Duration::from_secs(60);

/// The size to store for `route` when `before` is stored and the run put `run` in the coherent
/// window by `SETTLED` (None: `before` stays). Only a setting that sends heaps to the sparse
/// windows lowers it, where a size measured with more in the window cost video memory for
/// nothing, and by half at most per run. With every heap in the window it only grows: a run that
/// stays in the menu has asked for a part of the heaps a level makes by then, and from a size
/// lowered to it the heaps of the next run that loads one would not fit and go to plain memory
/// (no image).
fn settled_need(route: &str, before: usize, run: usize) -> Option<usize> {
    (route.starts_with("sparse") && run < before).then(|| run.max(before / 2))
}

/// The title has asked for `bytes` of graphics memory UCL places in the coherent window so far
/// in this run (0: its GPU heaps all went to the sparse windows): the next run makes the window
/// that large (this one has the size it was made with).
pub fn note_coherent_need(bytes: usize) {
    let prev = NOTED.fetch_max(bytes, std::sync::atomic::Ordering::Relaxed);
    static SETTLE: std::sync::Once = std::sync::Once::new();
    SETTLE.call_once(|| {
        let _ = std::thread::Builder::new().name("ucl-uma-coherent".into()).spawn(|| {
            std::thread::sleep(SETTLED);
            settle_coherent_need();
        });
    });
    if bytes <= prev {
        return;
    }
    let _g = COHERENT_FILE.lock().unwrap();
    let route = crate::hle::kernelx::coherent_heaps_route();
    let f = coherent_file(&route);
    if bytes > std::fs::read_to_string(&f).map_or(0, |s| stored_need(&s)) {
        if let Some(d) = f.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(&f, bytes.to_string());
        let cap = max_coherent_bytes(configured_runtime_windows());
        let headroom = coherent_headroom_for(crate::util::under_wine());
        crate::xlog_info!("UMA: the title's graphics memory for the coherent window: {} MB (up to {} MB from the next run)", bytes >> 20, (bytes + headroom).min(cap) >> 20);
    }
}

/// `SETTLED` into the run: the size stored for this run's `UCL_COHERENT_HEAPS` comes down
/// towards what the run put in the coherent window (`settled_need`).
fn settle_coherent_need() {
    let _g = COHERENT_FILE.lock().unwrap();
    let run = NOTED.load(std::sync::atomic::Ordering::Relaxed);
    let route = crate::hle::kernelx::coherent_heaps_route();
    let f = coherent_file(&route);
    let before = std::fs::read_to_string(&f).map_or(0, |s| stored_need(&s));
    if let Some(next) = settled_need(&route, before, run) {
        let _ = std::fs::write(&f, next.to_string());
        crate::xlog_info!(
            "UMA: this run put {} MB of the title's graphics memory in the coherent window, {} MB were stored for '{route}' (UCL_COHERENT_HEAPS): the next run makes it {} MB",
            run >> 20,
            before >> 20,
            (next + coherent_headroom_for(crate::util::under_wine())).min(max_coherent_bytes(configured_runtime_windows())) >> 20
        );
    }
}

impl Uma {
    /// The first committed coherent window (None: none).
    pub fn committed_window(&self) -> Option<usize> {
        (0..self.kinds.len()).find(|&k| self.is_committed_window(k))
    }
}

/// The title's graphics memory (created on first use; `UCL_UMA_MB`, default 2048;
/// `UCL_UMA_WINDOWS=4|8|16`, default 4, with 8/16 requiring `UCL_HEAP_WINDOWS=1`).
/// Per-window write-watched sub-ranges of mixed driver windows (`UCL_UMA_DRIVER=mixed:...`): only
/// their CUSTOM segments are write-watched, not the GPU_UPLOAD one.
static DRIVER_WATCH_SEGMENTS: Mutex<Vec<(usize, Vec<(usize, usize)>)>> = Mutex::new(Vec::new());

/// Window `k` was remade as several driver-heap segments; only `segs` are write-watched.
pub fn set_driver_watch_segments(k: usize, segs: Vec<(usize, usize)>) {
    let mut g = DRIVER_WATCH_SEGMENTS.lock().unwrap();
    if let Some(entry) = g.iter_mut().find(|(wk, _)| *wk == k) {
        entry.1 = segs;
    } else {
        g.push((k, segs));
    }
}

fn driver_watch_segments(k: usize) -> Option<Vec<(usize, usize)>> {
    let g = DRIVER_WATCH_SEGMENTS.lock().unwrap();
    g.iter().find(|(wk, _)| *wk == k).map(|(_, segs)| segs.clone())
}

pub fn get() -> Option<&'static Uma> {
    GLOBAL
        .get_or_init(|| {
            if std::env::var_os("UCL_NO_UMA").is_some() {
                crate::xlog_info!("UMA: disabled (UCL_NO_UMA) – plain allocations");
                return None;
            }
            let mb = std::env::var("UCL_UMA_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2048);
            let req = configured_runtime_windows();
            let coherent = coherent_hint_for(req);
            let u = if req > MAX_WINDOWS {
                Uma::for_runtime_windows((mb << 20).max(coherent), coherent, req).or_else(|| {
                    crate::xlog_error!(
                        "UMA: UCL_UMA_WINDOWS={req} asked for, but {req} aligned windows ({} GiB) could not be reserved below 1 TiB – falling back to {MAX_WINDOWS}: {}",
                        req * 4,
                        if view_windows(req) > 0 {
                            "GPU views of the title's memory stay outside the windows and shaders read 0 there (an empty 3D world)"
                        } else {
                            "the extra windows are not there"
                        }
                    );
                    let fallback = coherent_hint_for(MAX_WINDOWS);
                    Uma::for_runtime_with((mb << 20).max(fallback), fallback)
                })
            } else {
                Uma::for_runtime_with((mb << 20).max(coherent), coherent)
            };
            match &u {
                Some(u) => {
                    let sparse_mb: Vec<String> = (0..u.shader_windows())
                        .filter(|&k| u.is_sparse_window(k))
                        .map(|k| format!("{}", u.buffer_size(k) >> 20))
                        .collect();
                    let sparse_n = sparse_mb.len();
                    let coh_n = u.windows();
                    let view_caps: Vec<usize> = (0..u.shader_windows())
                        .filter(|&k| u.is_view_window(k))
                        .map(|k| u.buffer_size(k) >> 20)
                        .collect();
                    let view_n = view_caps.len();
                    let view_desc = if view_caps.iter().any(|&cap| cap < (WINDOW >> 20)) {
                        let caps: Vec<String> = view_caps.iter().map(|cap| cap.to_string()).collect();
                        format!("{view_n} view window(s) ({} MB buf cap)", caps.join("+"))
                    } else {
                        format!("{view_n} view window(s)")
                    };
                    crate::xlog_info!(
                        "UMA: {} sparse VRAM window(s) ({} MB VA) + {} coherent window(s) ({} MB) + {} for GPU views at {:#x}",
                        sparse_n,
                        sparse_mb.join("+"),
                        coh_n,
                        u.size() >> 20,
                        view_desc,
                        u.base()
                    );
                }
                None => crate::xlog_warn!("UMA: could not reserve {mb} MB at a 4 GiB-aligned address – plain allocations"),
            }
            u
        })
        .as_ref()
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod auto_cap_tests;

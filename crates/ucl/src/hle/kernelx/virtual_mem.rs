//! Virtual memory reservations, commits, protection, queries, and title-region tracking.

use super::*;

// ---------------------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------------------

pub const MEM_GRAPHICS: u32 = 0x1000_0000;
pub const MEM_TITLE: u32 = 0x4000_0000;
const STD_ALLOC_MASK: u32 = 0x1000 | 0x2000 | 0x8_0000 | 0x10_0000 | 0x20_0000 | 0x100_0000;
/// Standard Win32 page access + PAGE_GUARD (0x100). Strips console PAGE_GRAPHICS_* bits as well
/// as PAGE_NOCACHE (0x200) and PAGE_WRITECOMBINE (0x400) so CPU-side texture/buffer upload scans
/// do not read uncached host memory on PC.
const STD_PROTECT_MASK: u32 = 0xFF | 0x100;

static WARNED_FLAGS: AtomicU32 = AtomicU32::new(0);

pub fn sanitize_alloc_type(t: u32) -> u32 {
    let s = t & STD_ALLOC_MASK;
    let dropped = t & !STD_ALLOC_MASK;
    if dropped != 0 && WARNED_FLAGS.fetch_or(dropped, Ordering::Relaxed) & dropped != dropped {
        crate::xlog_debug!("VirtualAlloc: dropping console allocation flags {dropped:#x}");
    }
    if s == 0 {
        0x1000 | 0x2000
    } else {
        s
    }
}

pub fn sanitize_protect(p: u32) -> u32 {
    let s = p & STD_PROTECT_MASK;
    if s & 0xFF == 0 {
        (s & !0xFF) | mem::PAGE_READWRITE
    } else {
        s
    }
}

/// Graphics address space the title reserved (no commit) that unified memory had no room for
/// – where it maps physical pages (a texture streaming pool): base → size. Write-watched, like
/// unified memory, so textures in it follow CPU writes (`d3d12x::title_textures`).
/// Base address -> size for GPU-visible plain-memory reservations (`VirtualAlloc` fallback).
pub(super) static GRAPHICS_RESERVATIONS: std::sync::Mutex<std::collections::BTreeMap<usize, usize>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
pub(super) static GRAPHICS_RESERVATIONS_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RESIDENCY_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Monotonic counter bumped whenever page commit, decommit, release, or protection changes.
pub(crate) fn residency_epoch() -> u64 {
    RESIDENCY_EPOCH.load(Ordering::Acquire)
}

pub(super) fn note_residency_change() {
    RESIDENCY_EPOCH.fetch_add(1, Ordering::Release);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TitleRegionKind {
    GpuFallback,
    CpuPlain,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct TitleRegion {
    pub(super) size: usize,
    pub(super) kind: TitleRegionKind,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CoherentAllocMeta {
    pub(super) size: usize,
    pub(super) noaccess_only: bool,
    pub(super) from_xmem: bool,
    /// Raw `PAGE_GRAPHICS_*` / Win32 protect flags (`VirtualAlloc`) or `XALLOC_ATTRIBUTES` (`XMemAllocDefault`).
    pub(super) flags_or_attrs: u64,
}

/// Title `VirtualAlloc` reservations outside UMA/sparse windows (`base -> TitleRegion`).
pub(super) static TITLE_REGIONS: std::sync::Mutex<std::collections::BTreeMap<usize, TitleRegion>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
/// Title allocations inside the UMA coherent window (`base -> CoherentAllocMeta`).
pub(super) static TITLE_COHERENT_ALLOCS: std::sync::Mutex<std::collections::BTreeMap<usize, CoherentAllocMeta>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

const PAGE_GRAPHICS_NOACCESS: u32 = 0x800;

pub(super) fn note_title_region(base: usize, size: usize, kind: TitleRegionKind) {
    if base == 0 || size == 0 {
        return;
    }
    TITLE_REGIONS.lock().unwrap().insert(base, TitleRegion { size, kind });
}

#[cfg(test)]
pub(super) fn forget_title_region(base: usize) {
    if base != 0 {
        TITLE_REGIONS.lock().unwrap().remove(&base);
    }
}

pub(super) fn note_title_coherent_alloc(base: usize, size: usize, protect: u32, from_xmem: bool, flags_or_attrs: u64) {
    if base == 0 || size == 0 {
        return;
    }
    let noaccess_only = !from_xmem
        && (protect & (PAGE_GRAPHICS_NOACCESS | PAGE_GRAPHICS_GPU_ACCESS)) == PAGE_GRAPHICS_NOACCESS;
    TITLE_COHERENT_ALLOCS.lock().unwrap().insert(
        base,
        CoherentAllocMeta {
            size,
            noaccess_only,
            from_xmem,
            flags_or_attrs,
        },
    );
}

pub(super) fn forget_title_coherent_alloc(base: usize) {
    if base != 0 {
        TITLE_COHERENT_ALLOCS.lock().unwrap().remove(&base);
    }
}

/// The title's blocks in the coherent windows, sorted, merged and apart.
pub(super) fn title_coherent_ranges() -> Vec<(usize, usize)> {
    let g = TITLE_COHERENT_ALLOCS.lock().unwrap_or_else(|e| e.into_inner());
    merge_ranges(&g.iter().filter(|(_, m)| !m.noaccess_only).map(|(&b, m)| (b, m.size)).collect::<Vec<_>>())
}

/// All live title allocations inside the coherent UMA windows `(base, size)` (including
/// `noaccess_only` allocations), for `va_sweep` attribution.
pub(crate) fn title_coherent_all_ranges() -> Vec<(usize, usize)> {
    let g = TITLE_COHERENT_ALLOCS.lock().unwrap_or_else(|e| e.into_inner());
    g.iter()
        .filter(|&(&b, m)| b != 0 && m.size > 0)
        .map(|(&b, m)| (b, m.size))
        .collect()
}

pub(super) fn is_readable_protect(protect: u32) -> bool {
    if protect == 0 || protect & (mem::PAGE_NOACCESS | mem::PAGE_GUARD) != 0 {
        return false;
    }
    protect
        & (mem::PAGE_READONLY
            | mem::PAGE_READWRITE
            | mem::PAGE_WRITECOPY
            | mem::PAGE_EXECUTE_READ
            | mem::PAGE_EXECUTE_READWRITE
            | mem::PAGE_EXECUTE_WRITECOPY)
        != 0
}

/// Generation counter incremented whenever `GRAPHICS_RESERVATIONS` changes.
pub fn graphics_reservations_gen() -> u64 {
    GRAPHICS_RESERVATIONS_GEN.load(Ordering::Acquire)
}

/// The title's graphics reservations (base, size).
pub fn graphics_reservations() -> Vec<(usize, usize)> {
    GRAPHICS_RESERVATIONS.lock().unwrap().iter().map(|(&b, &s)| (b, s)).collect()
}

/// Snapshot of kernelx-tracked title memory ranges split by owner bucket, for lock-free
/// `VirtualQuery` attribution without holding any kernelx locks during the address-space walk.
#[derive(Clone, Debug, Default)]
pub(crate) struct TitleMemoryBuckets {
    pub gpu_fallback: Vec<(usize, usize)>,
    pub cpu_plain: Vec<(usize, usize)>,
    pub phys_pool: Vec<(usize, usize)>,
}

/// Snapshot kernelx-tracked ranges outside the UMA coherent/sparse windows, split into
/// GPU-fallback reservations, plain CPU title regions, and physical-page pools/away mappings.
pub(crate) fn title_memory_buckets() -> TitleMemoryBuckets {
    use std::sync::PoisonError;
    let mut gpu_fallback: Vec<(usize, usize)> = GRAPHICS_RESERVATIONS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .map(|(&b, &s)| (b, s))
        .collect();
    let mut cpu_plain = Vec::new();
    for (&base, &region) in TITLE_REGIONS.lock().unwrap_or_else(PoisonError::into_inner).iter() {
        match region.kind {
            TitleRegionKind::GpuFallback => gpu_fallback.push((base, region.size)),
            TitleRegionKind::CpuPlain => cpu_plain.push((base, region.size)),
        }
    }
    let mut phys_pool: Vec<(usize, usize)> = PHYS_BLOCKS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .values()
        .filter(|b| b.home != 0 && b.count != 0)
        .map(|b| (b.home, b.count.saturating_mul(PHYS_PAGE)))
        .collect();
    if let Some(away) = AWAY.lock().unwrap_or_else(PoisonError::into_inner).as_ref() {
        phys_pool.extend(away.at.keys().map(|&va| (va, PHYS_PAGE)));
    }
    TitleMemoryBuckets { gpu_fallback, cpu_plain, phys_pool }
}

/// The title's memory as (base, bytes): its graphics reservations, its other VirtualAlloc
/// regions, its allocations in the coherent window and the homes of its physical pages; for a
/// scan of UCL's own memory that leaves the title's alone (`gpu::nv_shader_heap`).
/// (A poisoned lock is read as it is: the sampler thread must not panic on it.)
pub(crate) fn title_memory_ranges() -> Vec<(usize, usize)> {
    use std::sync::PoisonError;
    let mut v: Vec<(usize, usize)> = GRAPHICS_RESERVATIONS.lock().unwrap_or_else(PoisonError::into_inner).iter().map(|(&b, &s)| (b, s)).collect();
    v.extend(TITLE_REGIONS.lock().unwrap_or_else(PoisonError::into_inner).iter().map(|(&b, r)| (b, r.size)));
    v.extend(TITLE_COHERENT_ALLOCS.lock().unwrap_or_else(PoisonError::into_inner).iter().map(|(&b, m)| (b, m.size)));
    v.extend(PHYS_BLOCKS.lock().unwrap_or_else(PoisonError::into_inner).values().filter(|b| b.home != 0).map(|b| (b.home, b.count.saturating_mul(PHYS_PAGE))));
    v
}

/// Whether `p` lies in one of the title's graphics reservations.
pub fn in_graphics_reservation(p: usize) -> bool {
    GRAPHICS_RESERVATIONS.lock().unwrap().range(..=p).next_back().is_some_and(|(&b, &s)| p < b + s)
}

pub(super) const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// Graphics memory (MEM_GRAPHICS, committed, no fixed address) comes from the unified
/// memory region the GPU uses directly (`gpu::uma`); a graphics reservation (no commit) is
/// write-watched address space of Windows; everything else from Windows.
/// The console's MEM_64K_PAGES (MEM_LARGE_PAGES | MEM_PHYSICAL): title memory of 64 KiB
/// pages – GPU-visible on the console like all title memory.
pub(super) const MEM_64K_PAGES: u32 = 0x2040_0000;

/// Commit `[a, a + n)` of a sparse window (the title's reservations there) and give it video
/// memory (`d3d12x::sparse`). With `UCL_SPARSE_LAZY_CPU=1`, 64 KiB-aligned `PAGE_READWRITE`
/// commits over reserved (or already read-write) non-`AWAY` sparse pages defer OS `MEM_COMMIT`
/// until first CPU access while mapping VRAM tiles immediately.
pub(super) unsafe fn commit_sparse(a: usize, n: usize, p: u32) -> *mut c_void {
    let protection = sanitize_protect(p);
    if lazy::sparse_cpu_enabled()
        && n > 0
        && protection == mem::PAGE_READWRITE
        && a.is_multiple_of(PHYS_PAGE)
        && n.is_multiple_of(PHYS_PAGE)
        && !lazy::phys_any(a, n)
    {
        if let Some(end) = a.checked_add(n) {
            let mut ok = true;
            let mut cur = a;
            let mut to_mark: Vec<(usize, usize)> = Vec::new();
            while cur < end {
                let mut m: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                if mem::VirtualQuery(cur as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0 || m.RegionSize == 0 {
                    ok = false;
                    break;
                }
                let reg_end = (m.BaseAddress as usize).saturating_add(m.RegionSize).min(end);
                if reg_end <= cur {
                    ok = false;
                    break;
                }
                if m.State == mem::MEM_RESERVE {
                    if !cur.is_multiple_of(PHYS_PAGE) || !reg_end.is_multiple_of(PHYS_PAGE) {
                        ok = false;
                        break;
                    }
                    to_mark.push((cur, reg_end - cur));
                } else if m.State == mem::MEM_COMMIT && m.Protect == mem::PAGE_READWRITE {
                    // Already committed read-write: keep committed as-is.
                } else {
                    ok = false;
                    break;
                }
                cur = reg_end;
            }
            if ok {
                for (s, len) in to_mark {
                    lazy::mark_sparse(s, len);
                }
                crate::hle::d3d12x::sparse::committed_with_protection(a, n, true);
                note_residency_change();
                return a as *mut c_void;
            }
        }
    }
    // (pages committed on first use there commit now: a lazy page is reserved as a whole)
    lazy::ensure_sparse(a, n);
    let q = commit_cpu_alloc(a as *const c_void, n, mem::MEM_COMMIT, protection);
    if !q.is_null() {
        crate::hle::d3d12x::sparse::committed_with_protection(q as usize, n, read_write(protection));
        note_residency_change();
    }
    q
}

/// A writable protection without PAGE_GUARD.
pub(super) fn read_write(protection: u32) -> bool {
    matches!(protection & 0xFF, 0x04 | 0x08 | 0x40 | 0x80) && protection & 0x100 == 0
}

fn own_process(process: HANDLE) -> bool {
    if process == unsafe { thr::GetCurrentProcess() } {
        return true;
    }
    let id = unsafe { thr::GetProcessId(process) };
    id != 0 && id == unsafe { thr::GetCurrentProcessId() }
}

unsafe fn note_protection(addr: *const c_void, size: usize, protection: u32) {
    crate::hle::d3d12x::sparse::protection_changed(addr as usize, size, read_write(protection));
    note_residency_change();
}

pub unsafe extern "system" fn VirtualAlloc(addr: *const c_void, size: usize, t: u32, p: u32) -> *mut c_void {
    use windows_sys::Win32::System::SystemServices::MEM_PHYSICAL;

    let _cost = super::super::api_cost::time(super::super::api_cost::Call::Memory);
    if !addr.is_null() {
        wait_pending_vm_range(addr as usize, size.max(0x1000));
    }
    if t == (mem::MEM_RESERVE | MEM_PHYSICAL) && p == mem::PAGE_NOACCESS && super::era32::active() {
        let q = super::era32::reserve(addr as usize, size);
        trace_mem("VirtualAlloc (ERA physical)", addr as usize, size, t as u64, p, q as usize);
        return q;
    }
    if let Some(q) = placeholders::alloc(addr, size, t, sanitize_protect(p)) {
        if !addr.is_null() && !q.is_null() {
            note_residency_change();
        }
        trace_mem("VirtualAlloc (placeholder)", addr as usize, size, t as u64, p, q as usize);
        return q;
    }
    let uma = crate::gpu::uma::get();
    // committing inside one of the title's reservations in a sparse window
    if !addr.is_null() && t & 0x1000 != 0 && uma.is_some_and(|u| u.is_sparse(addr as usize)) {
        let q = commit_sparse(addr as usize, size, p);
        trace_mem("VirtualAlloc (sparse commit)", addr as usize, size, t as u64, p, q as usize);
        return q;
    }
    // committing in a GPU view (a view window): plain pages, as before the views had windows –
    // never the sparse windows' commit, whose tiles would take these pages for the view's bytes
    if !addr.is_null() && t & 0x1000 != 0 && uma.is_some_and(|u| u.is_view(addr as usize)) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::xlog_warn!("kernelx: the title commits memory in a GPU view ({addr:?}, {size:#x} bytes): plain pages there, which the GPU does not see"));
    }
    // a GPU view of the title's CPU memory (`mirrors`) with a CPU view waiting for it: in the view
    // windows (16 windows), where shaders reach it; the CPU view stays where it is. Taken before
    // the 64 KiB-page branch below: that one is for the CPU view, which is reserved first.
    if addr.is_null() && t & 0x2000 != 0 && mirrors::is_gpu_view_reservation(t, p) && mirrors::would_pair(size) {
        if let Some((u, q)) = uma.and_then(|u| Some((u, u.view_reserve(size)?))) {
            if mirrors::reserved(q, size, t, p) {
                trace_mem("VirtualAlloc (GPU view, view windows)", 0, size, t as u64, p, q);
                return q as *mut c_void;
            }
            // (another thread paired that CPU view in the meantime: as before the windows)
            u.view_release(q);
        }
    }
    // the title's own reservations of 64 KiB pages: in a sparse window, so the GPU sees them.
    // Skip CPU-inaccessible GPU-view mirror reservations (`PAGE_NOACCESS | PAGE_GRAPHICS_NOACCESS`):
    // their pixels live in the paired CPU view (`mirrors::source`), so putting them in sparse VA
    // wastes sparse address space and write-watch overhead while still needing mirror pairing.
    if addr.is_null() && t & 0x2000 != 0 && t & MEM_64K_PAGES == MEM_64K_PAGES && !mirrors::is_gpu_view_reservation(t, p) {
        if let Some(q) = uma.and_then(|u| u.sparse_reserve(size)) {
            if t & 0x1000 != 0 && commit_sparse(q, size, p).is_null() {
                uma.map(|u| u.sparse_release(q));
                return std::ptr::null_mut();
            }
            mirrors::reserved(q, size, t, p);
            trace_mem("VirtualAlloc (64K pages, sparse)", 0, size, t as u64, p, q);
            return q as *mut c_void;
        }
    }
    if addr.is_null() && t & MEM_GRAPHICS != 0 && t & 0x1000 != 0 {
        let align = if t & 0x8000_0000 != 0 {
            4 << 20
        } else if t & 0x2000_0000 != 0 && t & 0x0040_0000 == 0 {
            2 << 20
        } else {
            crate::gpu::uma::GRAIN
        };
        let rounded = size.max(1).div_ceil(align) * align;
        if let Some((q, _)) = crate::hle::d3d12x::sparse::alloc_lazy(rounded, align) {
            trace_mem("VirtualAlloc (graphics, sparse VRAM)", 0, rounded, t as u64, p, q);
            return q as *mut c_void;
        }
        if let Some(q) = uma.and_then(|u| u.alloc(rounded, align)) {
            note_title_coherent_alloc(q as usize, rounded, p, false, p as u64);
            trace_mem("VirtualAlloc (graphics, UMA)", 0, rounded, t as u64, p, q as usize);
            return q as *mut c_void;
        }
    }
    if addr.is_null() && t & MEM_GRAPHICS != 0 && t & 0x2000 != 0 && t & 0x1000 == 0 && !mirrors::is_gpu_view_reservation(t, p) {
        // on the console all graphics memory is GPU-visible, reserved address space too (titles
        // reserve a range, then commit or map pages and place resources in it): prefer the
        // sparse VRAM windows first so reservations consume zero system RAM until committed
        let reserved = if t & 0x8000_0000 != 0 {
            let rounded = size.max(1).div_ceil(4 << 20) * (4 << 20);
            uma.and_then(|u| u.sparse_alloc(rounded, 4 << 20)).map(|(q, _)| q)
        } else {
            uma.and_then(|u| u.sparse_reserve(size))
        };
        if let Some(q) = reserved {
            mirrors::reserved(q, size, t, p);
            trace_mem("VirtualAlloc (graphics reserve, sparse)", 0, size, t as u64, p, q);
            return q as *mut c_void;
        }
        if let Some(q) = uma.and_then(|u| u.reserve(size, 0x1_0000)) {
            note_title_coherent_alloc(q as usize, size, p, false, p as u64);
            mirrors::reserved(q as usize, size, t, p);
            trace_mem("VirtualAlloc (graphics reserve, UMA)", 0, size, t as u64, p, q as usize);
            return q as *mut c_void;
        }
        let q = mem::VirtualAlloc(addr, size, mem::MEM_RESERVE | MEM_WRITE_WATCH, sanitize_protect(p));
        if !q.is_null() {
            GRAPHICS_RESERVATIONS.lock().unwrap().insert(q as usize, size);
            GRAPHICS_RESERVATIONS_GEN.fetch_add(1, Ordering::Release);
            note_title_region(q as usize, size, TitleRegionKind::GpuFallback);
            return q;
        }
    }
    // the title's GPU heaps (committed with a GPU-accessible PAGE_GRAPHICS_* protection,
    // excluding PAGE_GRAPHICS_NOACCESS): in the coherent window, which the GPU reads where it is –
    // one copy (a retail game's 4.4 GB; as plain memory its shaders read zeros, in the sparse
    // windows video memory would have doubled them). The window is as large as what the title put
    // in it last time with this setting (`uma::coherent_hint`).
    if addr.is_null() && t & 0x1000 != 0 && p & PAGE_GRAPHICS_GPU_ACCESS != 0 && size <= crate::gpu::uma::MAX_SIZE && std::env::var("UCL_COHERENT_HEAPS").map_or(true, |v| v != "0") {
        let align = if t & 0x2000_0000 != 0 && t & 0x0040_0000 == 0 { 2 << 20 } else { crate::gpu::uma::GRAIN };
        static ASKED: AtomicUsize = AtomicUsize::new(0);
        // `UCL_COHERENT_HEAPS=sparse[:min_mb[:max_total_mb]]`: heaps of at least `min_mb` MB
        // (all with no min) go to sparse windows 1+ (`alloc_lazy_above`) while under local VRAM /
        // host RAM pressure thresholds and within the optional `max_total_mb` live byte budget.
        // Keeping allocations above window 0 preserves low-4 GiB space for 32-bit descriptor heaps;
        // skipping `PAGE_GUARD` protects guard semantics; freeing via `VirtualFree` returns budget.
        if p & 0x100 == 0 {
            if let Some(policy) = sparse_heaps_policy().filter(|pol| size >= pol.min_bytes) {
                let pressure = crate::hle::d3d12x::vram::sparse_coherent_pressure_active();
                if let SparseCoherentOutcome::Allocated { addr: q, actual, live_bytes } =
                    try_alloc_sparse_coherent_with(
                        &SPARSE_COHERENT,
                        size,
                        align,
                        policy,
                        pressure,
                        |va| va < 0x1_0000_0000 || uma.is_some_and(|u| u.window_of(va) == Some(0)),
                        |rounded, al| crate::hle::d3d12x::sparse::alloc_lazy_above(rounded, al),
                        |va| {
                            let _ = crate::hle::d3d12x::sparse::free(va);
                        },
                    )
                {
                    let cap_suffix = policy
                        .max_total_bytes
                        .map_or_else(String::new, |cap| format!(" / {} MB cap", cap >> 20));
                    crate::xlog_info!(
                        "kernelx: GPU heap {} MB in sparse VRAM via UCL_COHERENT_HEAPS (live {} MB{cap_suffix})",
                        size >> 20,
                        live_bytes >> 20,
                    );
                    trace_mem("VirtualAlloc (graphics heap, sparse VRAM)", 0, actual, t as u64, p, q);
                    crate::gpu::uma::note_coherent_need(ASKED.load(Ordering::Relaxed));
                    return q as *mut c_void;
                }
            }
        }
        let asked = ASKED.fetch_add(size, Ordering::Relaxed) + size;
        crate::gpu::uma::note_coherent_need(asked);
        if let Some(u) = uma {
            // what UCL keeps of the window for itself (readback heaps; its per-draw arguments have
            // a pool of their own)
            const KEEP: usize = 96 << 20;
            let fits = u.size().saturating_sub(u.used()) >= size + KEEP;
            if let Some(q) = fits.then(|| u.alloc(size, align)).flatten() {
                note_title_coherent_alloc(q as usize, size, p, false, p as u64);
                trace_mem("VirtualAlloc (graphics, coherent window)", 0, size, t as u64, p, q as usize);
                return q as *mut c_void;
            }
            // diagnostic: a GPU heap the coherent window has no room for (plain memory from here)
            static UNFIT: AtomicUsize = AtomicUsize::new(0);
            static UNFIT_BYTES: AtomicUsize = AtomicUsize::new(0);
            let k = UNFIT.fetch_add(1, Ordering::Relaxed) + 1;
            let total = UNFIT_BYTES.fetch_add(size, Ordering::Relaxed) + size;
            if k <= 8 || k.is_power_of_two() {
                let (free, _, used, _) = u.committed_state();
                crate::xlog_warn!("kernelx: a GPU heap of {} MB does not fit in the coherent window ({} MB used, {} MB free): #{k}, {} MB in all", size >> 20, used >> 20, free >> 20, total >> 20);
            }
        }
    }
    // GPU-visible title memory the windows above had no room for (a retail game: a 24 GB
    // reservation of 64 KiB pages, 2.2 GB of large pages with a graphics protection) is plain
    // memory here. Textures the title places in it are kept in step with it
    // (`d3d12x::title_textures`), which needs its CPU writes to be seen: it is write-watched
    // like a graphics reservation. Without that such a texture was uploaded once, empty, and
    // never again (the game's glyph atlas: its menus lost their x-height letters).
    if gpu_visible_fallback(addr, t, p) {
        let q = reserve_watched(size, t, p);
        if !q.is_null() {
            note_title_region(q as usize, size, TitleRegionKind::GpuFallback);
            if mirrors::reserved(q as usize, size, t, p)
                && mirrors::is_gpu_view_reservation(t, p)
                && uma.is_some_and(|u| !u.is_view(q as usize))
            {
                crate::gpu::uma::note_needs_view_windows();
            }
            trace_mem("VirtualAlloc (GPU-visible, write-watched)", addr as usize, size, t as u64, p, q as usize);
            return q;
        }
    }
    let alloc_type = sanitize_alloc_type(t);
    let protection = sanitize_protect(p);
    let commit_only = alloc_type & (mem::MEM_COMMIT | mem::MEM_RESERVE) == mem::MEM_COMMIT && !addr.is_null() && size != 0;
    let guest = if commit_only { super::era32::commit(addr as usize, size, alloc_type, protection) } else { None };
    let mut q = guest.unwrap_or_else(|| commit_cpu_alloc(addr, size, alloc_type, protection));
    // ERA can commit into a free part of its guest window. Reserve only the
    // exact requested range, never rounding the base down over a neighbour.
    let reserve_guest = q.is_null() && t == mem::MEM_COMMIT && !addr.is_null() && size != 0
        && (addr as usize).is_multiple_of(PHYS_PAGE) && fnd::GetLastError() == fnd::ERROR_INVALID_ADDRESS
        && keep_last_error(|| super::era32::guest_range(addr as usize, size));
    if reserve_guest {
        q = commit_cpu_alloc(addr, size, mem::MEM_RESERVE | mem::MEM_COMMIT, protection);
    }
    if !addr.is_null() && !q.is_null() {
        note_residency_change();
    }
    if !q.is_null() && (t & mem::MEM_RESERVE != 0 || addr.is_null() || reserve_guest) {
        let tracked = if addr.is_null() {
            size
        } else {
            (addr as usize).saturating_add(size).saturating_sub(q as usize).max(size)
        };
        note_title_region(q as usize, tracked, TitleRegionKind::CpuPlain);
    }
    trace_mem("VirtualAlloc", addr as usize, size, t as u64, p, q as usize);
    q
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SparseCoherentPolicy {
    pub(super) min_bytes: usize,
    pub(super) max_total_bytes: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SparseRouteSkip {
    BudgetCap,
    Pressure,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SparseCoherentStats {
    pub(super) live_bytes: usize,
    pub(super) routed_heaps: u64,
    pub(super) total_routed_bytes: u64,
    pub(super) capped_heaps: u64,
    pub(super) pressure_skipped_heaps: u64,
}

pub(super) struct SparseCoherentTracker {
    live_bytes: usize,
    allocs: std::collections::HashMap<usize, usize>,
    stats: SparseCoherentStats,
}

impl SparseCoherentTracker {
    pub(super) fn new() -> Self {
        Self {
            live_bytes: 0,
            allocs: std::collections::HashMap::new(),
            stats: SparseCoherentStats::default(),
        }
    }

    pub(super) fn try_reserve(
        &mut self,
        rounded: usize,
        policy: SparseCoherentPolicy,
        pressure_active: bool,
    ) -> Result<usize, SparseRouteSkip> {
        if pressure_active {
            self.stats.pressure_skipped_heaps += 1;
            return Err(SparseRouteSkip::Pressure);
        }
        let next = self.live_bytes.checked_add(rounded);
        if let Some(cap) = policy.max_total_bytes {
            if next.is_none_or(|n| n > cap) {
                self.stats.capped_heaps += 1;
                return Err(SparseRouteSkip::BudgetCap);
            }
        }
        let next = next.ok_or(SparseRouteSkip::BudgetCap)?;
        self.live_bytes = next;
        self.stats.live_bytes = next;
        Ok(next)
    }

    pub(super) fn confirm(&mut self, addr: usize, reserved: usize, actual: usize) -> usize {
        if actual != reserved {
            self.live_bytes = self.live_bytes.saturating_sub(reserved).saturating_add(actual);
        }
        if let Some(prev) = self.allocs.insert(addr, actual) {
            self.live_bytes = self.live_bytes.saturating_sub(prev);
        }
        self.stats.live_bytes = self.live_bytes;
        self.stats.routed_heaps += 1;
        self.stats.total_routed_bytes = self.stats.total_routed_bytes.saturating_add(actual as u64);
        self.live_bytes
    }

    pub(super) fn cancel(&mut self, reserved: usize) {
        self.live_bytes = self.live_bytes.saturating_sub(reserved);
        self.stats.live_bytes = self.live_bytes;
    }

    pub(super) fn take_alloc(&mut self, addr: usize) -> Option<usize> {
        self.allocs.remove(&addr)
    }

    pub(super) fn release_budget(&mut self, len: usize) {
        self.live_bytes = self.live_bytes.saturating_sub(len);
        self.stats.live_bytes = self.live_bytes;
    }

    #[cfg(test)]
    pub(super) fn forget(&mut self, addr: usize) -> Option<usize> {
        let len = self.take_alloc(addr)?;
        self.release_budget(len);
        Some(len)
    }

    pub(super) fn stats(&self) -> SparseCoherentStats {
        self.stats
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SparseCoherentOutcome {
    Allocated { addr: usize, actual: usize, live_bytes: usize },
    Declined,
}

/// Reserve budget under `tracker` (dropping its mutex guard before entering `match`), allocate
/// above sparse window 0 via `alloc_sparse`, reject/release any window-0 spill immediately,
/// and confirm or cancel without ever re-entering the mutex while locked.
pub(super) unsafe fn try_alloc_sparse_coherent_with(
    tracker: &std::sync::Mutex<SparseCoherentTracker>,
    size: usize,
    align: usize,
    policy: SparseCoherentPolicy,
    pressure: bool,
    is_window0: impl FnOnce(usize) -> bool,
    alloc_sparse: impl FnOnce(usize, usize) -> Option<(usize, usize)>,
    release_sparse: impl FnOnce(usize),
) -> SparseCoherentOutcome {
    let rounded = size.max(1).div_ceil(align) * align;
    let decision = tracker.lock().unwrap().try_reserve(rounded, policy, pressure);
    match decision {
        Ok(_) => {
            if let Some((q, actual)) = alloc_sparse(rounded, align) {
                if is_window0(q) {
                    release_sparse(q);
                    tracker.lock().unwrap().cancel(rounded);
                    return SparseCoherentOutcome::Declined;
                }
                let live_bytes = tracker.lock().unwrap().confirm(q, rounded, actual);
                return SparseCoherentOutcome::Allocated { addr: q, actual, live_bytes };
            }
            tracker.lock().unwrap().cancel(rounded);
        }
        Err(reason) => {
            let stats = tracker.lock().unwrap().stats();
            let count = match reason {
                SparseRouteSkip::BudgetCap => stats.capped_heaps,
                SparseRouteSkip::Pressure => stats.pressure_skipped_heaps,
            };
            if count <= 4 || count.is_power_of_two() {
                let label = match reason {
                    SparseRouteSkip::BudgetCap => "sparse budget cap",
                    SparseRouteSkip::Pressure => "VRAM/RAM pressure",
                };
                crate::xlog_info!(
                    "kernelx: coherent GPU heap {} MB kept in coherent UMA ({label}; live sparse {} MB, routed {}, capped {}, pressure-skipped {})",
                    size >> 20,
                    stats.live_bytes >> 20,
                    stats.routed_heaps,
                    stats.capped_heaps,
                    stats.pressure_skipped_heaps,
                );
            }
        }
    }
    SparseCoherentOutcome::Declined
}

/// Remove `addr` from `tracker` BEFORE `release_va` frees the sparse reservation (preventing
/// VA-reuse ABA), then subtract the freed budget AFTER `release_va` returns.
pub(super) fn free_sparse_coherent_with(
    tracker: &std::sync::Mutex<SparseCoherentTracker>,
    addr: usize,
    release_va: impl FnOnce(usize),
) -> Option<usize> {
    let bytes = tracker.lock().unwrap().take_alloc(addr);
    release_va(addr);
    if let Some(len) = bytes {
        tracker.lock().unwrap().release_budget(len);
    }
    bytes
}

static SPARSE_COHERENT: std::sync::LazyLock<std::sync::Mutex<SparseCoherentTracker>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(SparseCoherentTracker::new()));

/// `UCL_COHERENT_HEAPS=sparse` (every GPU heap), `sparse:min_mb` (heaps >= `min_mb`), or
/// `sparse:min_mb:max_total_mb` (also cap cumulative live routed sparse VRAM bytes). Read once.
fn sparse_heaps_policy() -> Option<SparseCoherentPolicy> {
    static POLICY: std::sync::OnceLock<Option<SparseCoherentPolicy>> = std::sync::OnceLock::new();
    *POLICY.get_or_init(|| std::env::var("UCL_COHERENT_HEAPS").ok().and_then(|v| parse_sparse_heaps_policy(&v)))
}

/// Which of the title's GPU heaps go to the coherent window, as the window's size is kept for
/// each (`uma::coherent_hint_for`).
pub(crate) fn coherent_heaps_route() -> String {
    heaps_route(std::env::var("UCL_COHERENT_HEAPS").ok().as_deref())
}

/// `coherent_heaps_route` of a value of `UCL_COHERENT_HEAPS`, read as `VirtualAlloc` reads it:
/// `off` (`0`: none), `sparse`, `sparse:N`, or `sparse:min:max`, else every heap (`uma::ALL_HEAPS`).
pub(super) fn heaps_route(v: Option<&str>) -> String {
    match v {
        Some("0") => "off".into(),
        Some(v) => match parse_sparse_heaps_policy(v) {
            Some(SparseCoherentPolicy { min_bytes: 0, max_total_bytes: None }) => "sparse".into(),
            Some(SparseCoherentPolicy { min_bytes, max_total_bytes: None }) => format!("sparse:{}", min_bytes >> 20),
            Some(SparseCoherentPolicy { min_bytes, max_total_bytes: Some(max_bytes) }) => {
                format!("sparse:{}:{}", min_bytes >> 20, max_bytes >> 20)
            }
            None => crate::gpu::uma::ALL_HEAPS.into(),
        },
        None => crate::gpu::uma::ALL_HEAPS.into(),
    }
}

fn parse_mb_component(raw: &str) -> Option<usize> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed.parse::<usize>().ok()?.checked_mul(1 << 20)
}

/// `sparse` -> `(0, None)`, `sparse:min` -> `(min MB, None)`,
/// `sparse:min:max` -> `(min MB, Some(max MB))`; anything else -> `None`.
pub(super) fn parse_sparse_heaps_policy(v: &str) -> Option<SparseCoherentPolicy> {
    let rest = v.trim().strip_prefix("sparse")?;
    if rest.is_empty() {
        return Some(SparseCoherentPolicy { min_bytes: 0, max_total_bytes: None });
    }
    let after_colon = rest.strip_prefix(':')?;
    let mut parts = after_colon.split(':');
    let min_bytes = parse_mb_component(parts.next()?)?;
    let max_total_bytes = match parts.next() {
        None => None,
        Some(max_raw) => Some(parse_mb_component(max_raw)?),
    };
    if parts.next().is_some() {
        return None;
    }
    Some(SparseCoherentPolicy { min_bytes, max_total_bytes })
}

/// `sparse` -> 0, `sparse:N[:cap]` -> N MB in bytes; anything else -> None
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn parse_sparse_heaps(v: &str) -> Option<usize> {
    parse_sparse_heaps_policy(v).map(|p| p.min_bytes)
}

/// Whether a VirtualAlloc that reached the plain-memory fallback is GPU-visible title memory
/// (a reservation with MEM_GRAPHICS, MEM_LARGE_PAGES / MEM_64K_PAGES or a GPU-accessible
/// PAGE_GRAPHICS_* protection, at no fixed address), which is reserved write-watched
/// (`reserve_watched`).
pub(super) fn gpu_visible_fallback(addr: *const c_void, t: u32, p: u32) -> bool {
    addr.is_null() && t & 0x2000 != 0 && (t & (MEM_GRAPHICS | 0x2000_0000) != 0 || p & PAGE_GRAPHICS_GPU_ACCESS != 0)
}

/// Plain memory for GPU-visible title memory, write-watched and recorded with the graphics
/// reservations (whose ranges `title_textures` watches; `VirtualFree` forgets it). Null if
/// Windows refuses it.
pub(super) unsafe fn reserve_watched(size: usize, t: u32, p: u32) -> *mut c_void {
    let q = mem::VirtualAlloc(std::ptr::null(), size, sanitize_alloc_type(t) | MEM_WRITE_WATCH, sanitize_protect(p));
    if !q.is_null() {
        GRAPHICS_RESERVATIONS.lock().unwrap().insert(q as usize, size);
        GRAPHICS_RESERVATIONS_GEN.fetch_add(1, Ordering::Release);
    }
    q
}

/// GPU-accessible console page protections: PAGE_GRAPHICS_READONLY (0x1000) through
/// PAGE_GRAPHICS_NOCACHE (0x40000), excluding PAGE_GRAPHICS_NOACCESS (0x800).
const PAGE_GRAPHICS_GPU_ACCESS: u32 = 0x7_F000;

/// `UCL_TRACE_MEM=1`: the title's allocations of 64 KiB or more (the first 60; `UCL_TRACE_MEM=n`:
/// the first n when n > 1)
pub(super) fn trace_mem(what: &str, addr: usize, size: usize, flags: u64, protect: u32, got: usize) {
    static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    static N: AtomicUsize = AtomicUsize::new(0);
    // the call being traced may have just set the title's last error: reading UCL_TRACE_MEM
    // (the first trace; 203 ERROR_ENVVAR_NOT_FOUND when unset) or logging must not change it
    keep_last_error(|| {
        let limit = *LIMIT.get_or_init(|| match std::env::var("UCL_TRACE_MEM") {
            Ok(v) => v.parse().ok().filter(|&n| n > 1).unwrap_or(60),
            Err(_) => 0,
        });
        if size >= 0x1_0000 && N.fetch_add(1, Ordering::Relaxed) < limit {
            crate::xlog_info!("mem: {what}({addr:#x}, {size:#x}, flags {flags:#x}, protect {protect:#x}) → {got:#x}");
        }
    })
}

/// `f` with the thread's last error as it was before.
pub(super) fn keep_last_error<R>(f: impl FnOnce() -> R) -> R {
    let e = unsafe { fnd::GetLastError() };
    let r = f();
    unsafe { fnd::SetLastError(e) };
    r
}

/// The part of `[a, a + n)` (`n == 0`: to the end of the reservation at `a`) that lies in a
/// paired CPU view (`mirrors`): the pages `source_going` tells sparse about. One atomic load
/// while nothing is paired; else a look at the pairs. While the page-mapping method shows pages
/// in GPU views (`mirrors::any_mapped`) any memory may hold the place of one that a tile shows:
/// all of `[a, a + n)` then (sparse decides by its own index whether a tile shows it); one atomic
/// load more while nothing is mapped.
unsafe fn source_part(a: usize, n: usize) -> Option<(usize, usize)> {
    if let Some((lo, len)) = mirrors::cpu_view_part(a, n) {
        #[cfg(test)]
        tests::SOURCES_GOING.with(|s| s.borrow_mut().push((lo, len, committed_page(lo))));
        return Some((lo, len));
    }
    if n != 0 && mirrors::any_mapped() {
        #[cfg(test)]
        tests::KEPT_GOING.with(|s| s.borrow_mut().push((a, n, committed_page(a))));
        return Some((a, n));
    }
    None
}

/// `os` decommits (or, with `release`, releases) pages of `[a, a + n)` (`n == 0`: to the end of
/// the reservation at `a`) in Windows. Those of a paired CPU view (`mirrors`) may be shown by
/// tiles of its GPU view, which a submit fills from them and scans with the sparse state's lock
/// held – that read faults on a page that goes meanwhile. So sparse is told around the call
/// (`sparse::source_decommit` / `source_release`): the pages are holes for every submit from
/// before Windows takes them until after, and a submit that asks Windows about them in between
/// does not take them back. Telling it only before left that gap. Call it with no lock held
/// that sparse takes (AWAY is fine: AWAY → sparse is the order); `os` runs with no lock of
/// sparse's held.
pub(super) unsafe fn source_going<R>(a: usize, n: usize, release: bool, os: impl FnOnce() -> R) -> R {
    source_part_going(source_part(a, n), release, os)
}

/// `source_going` for a part looked up before (`source_part`: a release unpairs the views
/// before Windows is called, and the part is not found after that).
unsafe fn source_part_going<R>(part: Option<(usize, usize)>, release: bool, os: impl FnOnce() -> R) -> R {
    match part {
        Some((lo, len)) if release => crate::hle::d3d12x::sparse::source_release(lo, len, os),
        Some((lo, len)) => crate::hle::d3d12x::sparse::source_decommit(lo, len, os),
        None => os(),
    }
}

/// Blocks of the unified memory region go back to it (MEM_RELEASE) or stay (MEM_DECOMMIT
/// zeroes them); others to Windows.
pub unsafe extern "system" fn VirtualFree(addr: *mut c_void, size: usize, t: u32) -> BOOL {
    let _cost = super::super::api_cost::time(super::super::api_cost::Call::Memory);
    let a = addr as usize & !0xFFF;
    // (asked before it goes)
    let n = if size > 0 { size.saturating_add(addr as usize - a) } else { reserved_from(a) };
    if a != 0 {
        wait_pending_vm_range(a, n.max(PHYS_PAGE));
    }
    let era = if t == mem::MEM_DECOMMIT && size > 0 {
        super::era32::decommit(addr as usize, size)
    } else if t == mem::MEM_RELEASE {
        super::era32::release(addr as usize, size)
    } else {
        None
    };
    let ok = era.unwrap_or_else(|| virtual_free(addr, size, t));
    if ok != 0 {
        note_residency_change();
        memory_changes::note([(a, a.saturating_add(n).saturating_add(0xFFF) & !0xFFF)]);
    }
    ok
}

#[cfg(test)]
pub fn note_memory_change_for_test(from: usize, to: usize) {
    memory_changes::note([(from, to)]);
}

/// The bytes from `a` to the end of the title's reservation that begins there (0: not known).
pub(super) fn reserved_from(a: usize) -> usize {
    let rest = |(start, len): (usize, usize)| (start + len).saturating_sub(a);
    if let Some(n) = placeholders::region_len(a) {
        return n;
    }
    if let Some(u) = crate::gpu::uma::get() {
        if u.is_sparse(a) {
            return u.sparse_reservation(a).map_or(0, rest);
        }
        if u.is_view(a) {
            return u.view_reservation(a).map_or(0, rest);
        }
        if u.contains(a) {
            return u.block_len(a).unwrap_or(0);
        }
    }
    let graphics = GRAPHICS_RESERVATIONS.lock().unwrap().get(&a).copied();
    graphics.or_else(|| TITLE_REGIONS.lock().unwrap().get(&a).map(|r| r.size)).unwrap_or(0)
}

unsafe fn virtual_free(addr: *mut c_void, size: usize, t: u32) -> BOOL {
    if let Some(ok) = placeholders::free(addr, size, t) {
        return ok;
    }
    if t & mem::MEM_RELEASE != 0 && t & mem::MEM_DECOMMIT == 0 && size == 0 {
        log_if_phys_home_free(addr as usize, size, t);
    }
    // the title's reservations in a sparse window: decommit (and on release give the address
    // space back); their video memory goes with it
    if let Some(u) = crate::gpu::uma::get().filter(|u| u.is_sparse(addr as usize)) {
        let a = addr as usize;
        let Some((n, release)) = reservation_part(a, size, t, u.sparse_reservation(a)) else { return 0 };
        if release {
            if n > 0 {
                // sparse first: under its lock, so no copy of CPU writes to video memory reads the
                // pages while they go (the submit thread's copy faulted on them). Drop AWAY
                // mappings before OS decommit so no concurrent remap/DirectStorage call reads
                // decommitted memory.
                crate::hle::d3d12x::sparse::decommitted(a, n);
                forget_title_mappings(a, n);
                let all_lazy = lazy::unmark_sparse_if_all(a, n);
                if source_going(a, n, false, || if all_lazy { 1 } else { mem::VirtualFree(addr, n, mem::MEM_DECOMMIT) }) == 0 {
                    return 0;
                }
                lazy::unmark_sparse(a, n);
            }
            // unpaired before the address can be handed out again; and the pages kept here show
            // nothing from now on, before then too (a submit would link a tile over it)
            lazy::unmark_sparse_all(a, n);
            mirrors::released(a);
            let gone = mirrors::place_gone(a, n);
            let _ = free_sparse_coherent_with(&SPARSE_COHERENT, a, |addr| {
                u.sparse_release(addr);
            });
            // (tiles may show pages kept here)
            if mirrors::any_mapped() {
                crate::hle::d3d12x::sparse::forget_mirrors(a, n);
            }
            crate::hle::d3d12x::sparse::remapped(&gone);
            return 1;
        }
        if n > 0 {
            let plan = prepare_away_decommit(a, n);
            let Some((da, dn)) = plan.os_range else {
                return 1;
            };
            if dn > 0 {
                crate::hle::d3d12x::sparse::decommitted(da, dn);
                let all_lazy = lazy::unmark_sparse_if_all(da, dn);
                if source_going(da, dn, false, || {
                    if all_lazy { 1 } else { mem::VirtualFree(da as *mut c_void, dn, mem::MEM_DECOMMIT) }
                }) == 0
                {
                    return 0;
                }
                lazy::unmark_sparse(da, dn);
            }
        }
        return 1;
    }
    // a GPU view in the view windows: what the GPU has of it goes first (`sparse::decommitted`
    // drops its tiles), then pages the title may have committed there; on release the pair, then
    // the address space
    if let Some(u) = crate::gpu::uma::get().filter(|u| u.is_view(addr as usize)) {
        let a = addr as usize;
        let Some((n, release)) = reservation_part(a, size, t, u.view_reservation(a)) else { return 0 };
        if release {
            if n > 0 {
                crate::hle::d3d12x::sparse::decommitted(a, n);
                forget_title_mappings(a, n);
                if mem::VirtualFree(addr, n, mem::MEM_DECOMMIT) == 0 {
                    return 0;
                }
            }
            mirrors::released(a);
            crate::hle::d3d12x::sparse::forget_imm_tiles(a, n);
            u.view_release(a);
        } else if n > 0 {
            let plan = prepare_away_decommit(a, n);
            if let Some((da, dn)) = plan.os_range {
                if dn > 0 {
                    crate::hle::d3d12x::sparse::decommitted(da, dn);
                    if mem::VirtualFree(da as *mut c_void, dn, mem::MEM_DECOMMIT) == 0 {
                        return 0;
                    }
                    note_mapping_range(da, dn);
                }
            }
        }
        trace_mem(if release { "VirtualFree (GPU view, released)" } else { "VirtualFree (GPU view, decommitted)" }, a, n, t as u64, 0, 1);
        return 1;
    }
    if let Some(u) = crate::gpu::uma::get().filter(|u| u.contains(addr as usize)) {
        if t & 0x8000 != 0 {
            // (the block stays committed in its window: nothing goes in Windows, the tiles do; the
            // pages the title mapped here, and the shown pages kept here, go before the block can
            // be handed out again)
            let a = addr as usize;
            let n = u.block_len(a).unwrap_or(0);
            forget_title_mappings(a, n);
            let gone = mirrors::place_gone(a, n);
            source_going(a, n, true, || ());
            mirrors::released(a);
            crate::hle::d3d12x::sparse::remapped(&gone);
            forget_title_coherent_alloc(a);
            return u.free(a) as BOOL;
        }
        if t & 0x4000 != 0 && size > 0 {
            window_use::zero(addr as *mut u8, size);
        }
        return 1;
    }
    // a decommit, or a release (of the whole reservation: size 0), of a paired CPU view or title
    // reservation: drop AWAY mappings and bookkeeping before Windows can hand the address out
    // again, and zero any cut 64 KiB mapped page in place rather than punching a hole in it.
    // Only exact `MEM_RELEASE` (with `size == 0`) and exact `MEM_DECOMMIT` enter these paths;
    // any other flag combination goes straight to Windows unchanged.
    // Size 0 names the whole reservation; Windows accepts any address in its first 4 KiB for that.
    let a = if size == 0 { addr as usize & !0xFFF } else { addr as usize };
    if t == mem::MEM_RELEASE && size == 0 {
        let graphics_len = GRAPHICS_RESERVATIONS.lock().unwrap().get(&a).copied();
        let part = source_part(a, graphics_len.unwrap_or(0));
        // a graphics reservation is unpaired before Windows can hand its address out again
        if graphics_len.is_some() {
            mirrors::released(a);
        }
        let (ok, gone) = source_part_going(part, true, || {
            let taken_graphics = GRAPHICS_RESERVATIONS.lock().unwrap().remove(&a);
            if taken_graphics.is_some() {
                GRAPHICS_RESERVATIONS_GEN.fetch_add(1, Ordering::Release);
            }
            let taken_region = TITLE_REGIONS.lock().unwrap().remove(&a);
            let drop_len = taken_graphics.or_else(|| taken_region.map(|r| r.size)).unwrap_or(0);
            let gone = if drop_len > 0 {
                forget_title_mappings(a, drop_len);
                mirrors::place_gone(a, drop_len)
            } else {
                Vec::new()
            };
            let ok = mem::VirtualFree(addr, size, t);
            #[cfg(test)]
            tests::run_after_plain_virtual_free_hook(a, ok);
            if ok == 0 {
                if let Some(len) = taken_graphics {
                    GRAPHICS_RESERVATIONS.lock().unwrap().insert(a, len);
                    GRAPHICS_RESERVATIONS_GEN.fetch_add(1, Ordering::Release);
                }
                if let Some(reg) = taken_region {
                    TITLE_REGIONS.lock().unwrap().insert(a, reg);
                }
                return (0, Vec::new());
            }
            (ok, gone)
        });
        if !gone.is_empty() {
            crate::hle::d3d12x::sparse::remapped(&gone);
        }
        return ok;
    }
    if t == mem::MEM_DECOMMIT {
        // If `a` lies inside a known reservation, verify the decommit stays within it before
        // touching AWAY or zeroing bytes so a call Windows refuses changes nothing.
        let tracked = {
            let from_title = TITLE_REGIONS
                .lock()
                .unwrap()
                .range(..=a)
                .next_back()
                .and_then(|(&start, r)| {
                    let end = start.checked_add(r.size.checked_next_multiple_of(0x1000)?)?;
                    (a < end).then_some((start, r.size, end))
                });
            from_title.or_else(|| {
                GRAPHICS_RESERVATIONS
                    .lock()
                    .unwrap()
                    .range(..=a)
                    .next_back()
                    .and_then(|(&start, &len)| {
                        let end = start.checked_add(len.checked_next_multiple_of(0x1000)?)?;
                        (a < end).then_some((start, len, end))
                    })
            })
        };
        let whole = if size == 0 {
            match tracked {
                Some((start, len, _)) if start == a => len,
                Some(_) => return mem::VirtualFree(addr, size, t),
                None => 0,
            }
        } else {
            if let Some((_, _, res_end)) = tracked {
                let req_end = a.checked_add(size).and_then(|e| e.checked_next_multiple_of(0x1000));
                if req_end.is_none_or(|e| e > res_end) {
                    return mem::VirtualFree(addr, size, t);
                }
            }
            size
        };
        let plan = if whole > 0 {
            prepare_away_decommit(a, whole)
        } else {
            DecommitPlan { os_range: Some((a, size)), trimmed: false }
        };
        if plan.trimmed {
            let Some((da, dn)) = plan.os_range else {
                return 1;
            };
            let part = source_part(da, dn);
            let ok = source_part_going(part, false, || {
                let ok = mem::VirtualFree(da as *mut c_void, dn, t);
                #[cfg(test)]
                tests::run_after_plain_virtual_free_hook(da, ok);
                ok
            });
            if ok != 0 {
                note_mapping_range(da, dn);
            }
            return ok;
        }
        let part = source_part(a, whole);
        let ok = source_part_going(part, false, || {
            let ok = mem::VirtualFree(addr, size, t);
            #[cfg(test)]
            tests::run_after_plain_virtual_free_hook(a, ok);
            ok
        });
        if ok != 0 && whole > 0 {
            note_mapping_range(a, whole);
        }
        return ok;
    }
    mem::VirtualFree(addr, size, t)
}

/// The part of the reservation `res` (start, bytes) that `VirtualFree(a, size, t)` gives back –
/// all of it on MEM_RELEASE or a decommit of size 0 – and whether it is a release. None: the
/// arguments do not name one (ERROR_INVALID_PARAMETER is set).
unsafe fn reservation_part(a: usize, size: usize, t: u32, res: Option<(usize, usize)>) -> Option<(usize, bool)> {
    let release = t & mem::MEM_RELEASE != 0;
    let decommit = t & mem::MEM_DECOMMIT != 0;
    let n = match res {
        _ if release == decommit || (release && size != 0) => None,
        Some((start, len)) if release || size == 0 => (start == a).then_some(len),
        Some((start, len)) => a.checked_add(size).is_some_and(|end| end <= start + len).then_some(size),
        None => None,
    };
    if n.is_none() {
        fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER);
    }
    n.map(|n| (n, release))
}

pub unsafe extern "system" fn VirtualFreeEx(proc_: HANDLE, addr: *mut c_void, size: usize, t: u32) -> BOOL {
    if own_process(proc_) {
        return VirtualFree(addr, size, t);
    }
    mem::VirtualFreeEx(proc_, addr, size, t)
}

pub unsafe extern "system" fn VirtualAllocEx(proc_: HANDLE, addr: *const c_void, size: usize, t: u32, p: u32) -> *mut c_void {
    if own_process(proc_) {
        return VirtualAlloc(addr, size, t, p);
    }
    mem::VirtualAllocEx(proc_, addr, size, sanitize_alloc_type(t), sanitize_protect(p))
}

/// `VirtualProtect` of a range with pages committed on first use (`lazy`), which the OS has as
/// reserved: read-write over lazy pages only is what they already are (Some: done, no page
/// committed); anything else commits them first (None: go on to the OS).
unsafe fn protect_lazy_sparse(addr: *const c_void, size: usize, protection: u32, old: *mut u32) -> Option<BOOL> {
    let a = addr as usize;
    if !lazy::sparse_any(a, size.max(1)) {
        return None;
    }
    if protection == mem::PAGE_READWRITE && lazy::sparse_all(a, size.max(1)) {
        if !old.is_null() {
            *old = mem::PAGE_READWRITE;
        }
        note_protection(addr, size, protection);
        return Some(1);
    }
    lazy::ensure_sparse(a, size.max(1));
    None
}

pub unsafe extern "system" fn VirtualProtect(addr: *const c_void, size: usize, p: u32, old: *mut u32) -> BOOL {
    if !addr.is_null() && size > 0 {
        wait_pending_vm_range(addr as usize, size);
    }
    let protection = sanitize_protect(p);
    if let Some(ok) = protect_lazy_sparse(addr, size, protection, old) {
        return ok;
    }
    let writable = read_write(protection);
    if !writable {
        crate::hle::d3d11x::before_read_only(addr as usize, size);
        note_protection(addr, size, protection);
    }
    let ok = super::era32::protect(addr as usize, size, protection, old)
        .unwrap_or_else(|| mem::VirtualProtect(addr, size, protection, old));
    if ok != 0 {
        if writable {
            note_protection(addr, size, protection);
        } else {
            note_residency_change();
        }
    }
    ok
}

pub unsafe extern "system" fn VirtualProtectEx(proc_: HANDLE, addr: *const c_void, size: usize, p: u32, old: *mut u32) -> BOOL {
    let protection = sanitize_protect(p);
    let own = own_process(proc_);
    if own && !addr.is_null() && size > 0 {
        crate::hle::d3d11x::tex_watch::before_kernel_write(addr as usize, size);
        wait_pending_vm_range(addr as usize, size);
    }
    if own {
        if let Some(ok) = protect_lazy_sparse(addr, size, protection, old) {
            return ok;
        }
    }
    let writable = read_write(protection);
    if own && !writable {
        crate::hle::d3d11x::before_read_only(addr as usize, size);
        note_protection(addr, size, protection);
    }
    // As in `VirtualProtect`, so that a page watch learns of a new way to write guest memory.
    let guest = if own { super::era32::protect(addr as usize, size, protection, old) } else { None };
    let ok = guest.unwrap_or_else(|| mem::VirtualProtectEx(proc_, addr, size, protection, old));
    if ok != 0 && own {
        if writable {
            note_protection(addr, size, protection);
        } else {
            note_residency_change();
        }
    }
    ok
}

/// Fast-path `VirtualQuery` / `VirtualQueryEx` / `XMemVirtualQuery` for a committed coherent
/// UMA window: `OpenExistingHeapFromAddress` makes a kernel `VirtualQuery` on a 4 GiB coherent
/// window walk the whole region (~75–80 ms, holding `MmLockAddressSpace`), stalling
/// `GetWriteWatch` on other threads. A committed coherent window is `PAGE_READWRITE` as a whole.
unsafe fn query_committed_window(address: *const c_void, mbi: *mut mem::MEMORY_BASIC_INFORMATION, len: usize) -> Option<usize> {
    let need = std::mem::size_of::<mem::MEMORY_BASIC_INFORMATION>();
    if mbi.is_null() || len < need {
        return None;
    }
    let addr = address as usize;
    let u = crate::gpu::uma::get()?;
    if !u.in_committed_window(addr, 1) {
        return None;
    }
    let k = u.window_of(addr)?;
    let (win_base, win_len) = u.window(k);
    let page_base = addr & !0xFFF;
    mbi.write_unaligned(mem::MEMORY_BASIC_INFORMATION {
        BaseAddress: page_base as *mut c_void,
        AllocationBase: win_base as *mut c_void,
        AllocationProtect: mem::PAGE_READWRITE,
        PartitionId: 0,
        RegionSize: (win_base + win_len).saturating_sub(page_base),
        State: mem::MEM_COMMIT,
        Protect: mem::PAGE_READWRITE,
        Type: mem::MEM_PRIVATE,
    });
    Some(need)
}

fn is_current_process(process: HANDLE) -> bool {
    process == (-1isize as HANDLE) || process == unsafe { thr::GetCurrentProcess() }
}

/// What the title committed in the sparse windows and UCL left for first use (`lazy`) is
/// reserved to the OS: told as committed read-write memory, as the title made it (the run of
/// such pages from the address). A reserved region in front of such pages ends where they start.
unsafe fn show_lazy_sparse(mbi: *mut mem::MEMORY_BASIC_INFORMATION, n: usize) {
    if mbi.is_null() || n < std::mem::size_of::<mem::MEMORY_BASIC_INFORMATION>() {
        return;
    }
    let m = &mut *mbi;
    let base = m.BaseAddress as usize;
    if m.State != mem::MEM_RESERVE {
        return;
    }
    let limit = base.saturating_add(m.RegionSize);
    if !lazy::sparse_is_marked(base) {
        if let Some(lazy_start) = lazy::sparse_first_in(base, limit) {
            m.RegionSize = lazy_start - base;
        }
        return;
    }
    let end = lazy::sparse_run_end(base, limit);
    m.State = mem::MEM_COMMIT;
    m.Protect = mem::PAGE_READWRITE;
    m.RegionSize = end - base;
}

/// Manually mapped title/game PE images are backed by `VirtualAlloc` (`MEM_PRIVATE`), whereas
/// OS-loaded images report `MEM_IMAGE`. Report `MEM_IMAGE` for committed regions inside a
/// mapped PE image so runtimes and collectors scanning `MEM_IMAGE` data segments discover
/// static roots in the title executable and its DLLs.
unsafe fn show_mapped_image(mbi: *mut mem::MEMORY_BASIC_INFORMATION, n: usize) {
    if mbi.is_null() || n < std::mem::size_of::<mem::MEMORY_BASIC_INFORMATION>() {
        return;
    }
    let m = &mut *mbi;
    if m.State == mem::MEM_COMMIT
        && crate::modules::image_base_for_addr(m.BaseAddress as usize).is_some()
    {
        m.Type = mem::MEM_IMAGE;
    }
}

pub unsafe extern "system" fn VirtualQuery(address: *const c_void, mbi: *mut mem::MEMORY_BASIC_INFORMATION, len: usize) -> usize {
    if !address.is_null() {
        wait_pending_vm_range(address as usize, 0x1000);
    }
    if let Some(n) = query_committed_window(address, mbi, len) {
        return n;
    }
    let n = mem::VirtualQuery(address, mbi, len);
    show_lazy_sparse(mbi, n);
    show_mapped_image(mbi, n);
    crate::hle::d3d11x::tex_watch::show_watched_protect(address as usize, mbi, n);
    n
}

pub unsafe extern "system" fn VirtualQueryEx(process: HANDLE, address: *const c_void, mbi: *mut mem::MEMORY_BASIC_INFORMATION, len: usize) -> usize {
    if is_current_process(process) {
        if !address.is_null() {
            wait_pending_vm_range(address as usize, 0x1000);
        }
        if let Some(n) = query_committed_window(address, mbi, len) {
            return n;
        }
        let n = mem::VirtualQueryEx(process, address, mbi, len);
        show_lazy_sparse(mbi, n);
        show_mapped_image(mbi, n);
        crate::hle::d3d11x::tex_watch::show_watched_protect(address as usize, mbi, n);
        return n;
    }
    mem::VirtualQueryEx(process, address, mbi, len)
}

/// The field at +48 of `XMEM_BASIC_INFORMATION` is 16 bytes; callers inspect more than its low
/// u32. Zero all of it, then write the flags we know: bit 0 is CPU-cached/readable memory, bit 1
/// is GPU-accessible memory. Never leave stack garbage in the rest of the field.
unsafe fn write_xmem_flags(info: *mut c_void, flags: u32) {
    let p = (info as *mut u8).add(48);
    std::ptr::write_bytes(p, 0, 16);
    p.cast::<u32>().write_unaligned(flags);
}

/// Whether the address is memory the title can use from the GPU: a coherent UMA window, or a
/// real sparse-VRAM reservation (not merely a PC address that falls in a sparse window by number).
fn xmem_gpu_visible(address: *const c_void) -> bool {
    let Some(u) = crate::gpu::uma::get() else { return false };
    let p = address as usize;
    u.is_committed(p) || u.is_title_address(p)
}

/// `BOOL XMemVirtualQuery(HANDLE process, const void* address, XMEM_BASIC_INFORMATION* info)`
/// (signature from XboxBvhBuilder.dll's call sites): MEMORY_BASIC_INFORMATION plus a 16-byte
/// flags field at +48. Bit 0 marks committed readable memory (CPU cached), bit 1 marks
/// GPU-accessible UMA / sparse-VRAM memory. The rest is written as zero, not left to the caller.
pub unsafe extern "system" fn XMemVirtualQuery(process: HANDLE, address: *const c_void, info: *mut c_void) -> BOOL {
    if info.is_null() {
        fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER);
        return 0;
    }
    let current = is_current_process(process);
    if current && !address.is_null() {
        wait_pending_vm_range(address as usize, 0x1000);
    }
    let mbi = info as *mut mem::MEMORY_BASIC_INFORMATION;
    if current && query_committed_window(address, mbi, std::mem::size_of::<mem::MEMORY_BASIC_INFORMATION>()).is_some() {
        write_xmem_flags(info, 1 | 2);
        return 1;
    }
    let n = mem::VirtualQueryEx(process, address, mbi, std::mem::size_of::<mem::MEMORY_BASIC_INFORMATION>());
    if n == 0 {
        return 0;
    }
    if is_current_process(process) {
        show_lazy_sparse(mbi, n);
        show_mapped_image(mbi, n);
        crate::hle::d3d11x::tex_watch::show_watched_protect(address as usize, mbi, n);
    }
    const READABLE: u32 = mem::PAGE_READONLY
        | mem::PAGE_READWRITE
        | mem::PAGE_WRITECOPY
        | mem::PAGE_EXECUTE_READ
        | mem::PAGE_EXECUTE_READWRITE
        | mem::PAGE_EXECUTE_WRITECOPY;
    let protect = (*mbi).Protect;
    let cpu = (*mbi).State == mem::MEM_COMMIT && (protect & mem::PAGE_GUARD) == 0 && (protect & READABLE) != 0;
    let gpu = xmem_gpu_visible(address);
    write_xmem_flags(info, (cpu as u32) | ((gpu as u32) << 1));
    1
}

#[cfg(test)]
mod mapped_image_tests {
    use super::*;

    #[test]
    fn show_mapped_image_guards_null_short_and_non_image_private_allocs() {
        unsafe {
            // Null / undersized output must be a safe no-op.
            show_mapped_image(std::ptr::null_mut(), 0);
            let mut mbi: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            mbi.State = mem::MEM_COMMIT;
            mbi.Type = mem::MEM_PRIVATE;
            show_mapped_image(&mut mbi, 4);
            assert_eq!(mbi.Type, mem::MEM_PRIVATE);

            // An ordinary private allocation outside UCL's manually-mapped PE registry stays MEM_PRIVATE.
            let p = mem::VirtualAlloc(std::ptr::null(), 0x1000, mem::MEM_COMMIT | mem::MEM_RESERVE, mem::PAGE_READWRITE);
            assert!(!p.is_null());
            let n = VirtualQuery(p, &mut mbi, std::mem::size_of::<mem::MEMORY_BASIC_INFORMATION>());
            assert_eq!(n, std::mem::size_of::<mem::MEMORY_BASIC_INFORMATION>());
            assert_eq!(mbi.State, mem::MEM_COMMIT);
            assert_eq!(mbi.Type, mem::MEM_PRIVATE);
            let _ = mem::VirtualFree(p, 0, mem::MEM_RELEASE);
        }
    }
}

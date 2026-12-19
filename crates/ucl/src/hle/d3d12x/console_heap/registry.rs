//! Console descriptor heap table, allocation, lifecycle, slot lookup, and exact-generation view-slot leases.

use super::*;

/// bytes of a CBV/SRV/UAV slot (T# / V#) and of a sampler slot (S#)
pub const SLOT: u32 = 32;
pub const SAMPLER_SLOT: u32 = 16;

/// Whose memory a heap's slots are in.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Memory {
    /// a sparse VRAM allocation in window 0
    Sparse,
    /// committed system RAM
    Uma,
    /// the title's (its allocation hook gave it: `kernelx::runtime_alloc`)
    Title,
}

pub(super) struct Heap {
    pub(super) generation: u64,
    pub(super) obj: usize,
    pub(super) shadow: usize,
    pub(super) n: u32,
    pub(super) pc_cpu: u64,
    /// 0: not shader visible
    pub(super) pc_gpu: u64,
    pub(super) inc: u32,
    pub(super) sampler: bool,
    /// views in the shared heap: the index there of each page's first SRV (`UNMAPPED`: the
    /// page has no place yet); empty: the heap's views are not in the shared heap
    pub(super) pages: Vec<u32>,
    /// views in the shared heap: each page's own descriptors (None: no slot of it was used yet);
    /// empty: they lie one after the other from `pc_cpu`
    pub(super) own: Vec<Option<std::sync::Arc<cpu_pages::Page>>>,
    /// shader visible as the title made it
    pub(super) visible: bool,
    pub(super) memory: Memory,
}

impl Heap {
    pub(super) fn slot_bytes(&self) -> u32 {
        if self.sampler {
            SAMPLER_SLOT
        } else {
            SLOT
        }
    }

    /// CPU handle of the SRV (the UAV is the next one) or standard sampler of slot `k` outside the shared heap.
    pub(super) fn own_cpu(&self, k: u32) -> u64 {
        if self.own.is_empty() {
            return self.pc_cpu + (if self.sampler { 1 } else { 2 }) * k as u64 * self.inc as u64;
        }
        // (0: the page has none yet, `slot` gives it some)
        self.own.get((k / PAGE_SLOTS) as usize).and_then(|p| p.as_ref()).map_or(0, |p| p.cpu() + 2 * (k % PAGE_SLOTS) as u64 * self.inc as u64)
    }

    /// Descriptor stride from the standard sampler half to the mirrored comparison sampler half
    /// in this heap's own PC descriptor heap (`GLOBAL_SAMPLER_HALF` for unhosted shader-visible
    /// heaps of 2048 descriptors; `self.n` for CPU-only / shared-mirror heaps of `2 * n` descriptors).
    pub(super) fn sampler_cmp_stride(&self) -> u32 {
        if !self.sampler {
            0
        } else {
            sampler_cmp_stride(self.n, self.pc_gpu != 0)
        }
    }

    /// CPU handle of the mirrored comparison sampler for slot `k` in this heap's own PC heap
    /// (`0` if not a sampler heap, no CPU base, or `k` falls outside the non-overlapping
    /// in-bounds mirrored range [`sampler_cmp_range`]).
    pub(super) fn own_cmp_cpu(&self, k: u32) -> u64 {
        if !self.sampler || self.pc_cpu == 0 {
            return 0;
        }
        let (lo, hi) = sampler_cmp_range(self.n, self.pc_gpu != 0);
        if k >= lo && k < hi {
            let stride = self.sampler_cmp_stride();
            self.pc_cpu + ((k + stride) as u64) * (self.inc as u64)
        } else {
            0
        }
    }

    /// The page of slot `k` gets its own descriptors if it has none yet. False: none are ready
    /// (`cpu_pages::refill`, with no lock held, makes some).
    fn want_own(&mut self, k: u32) -> bool {
        if let Some(p @ None) = self.own.get_mut((k / PAGE_SLOTS) as usize) {
            *p = cpu_pages::take();
            return p.is_some();
        }
        true
    }

    /// What keeps the own descriptors of slot `k` this heap's (besides the heap object).
    pub(super) fn own_page(&self, k: u32) -> Option<std::sync::Arc<cpu_pages::Page>> {
        self.own.get((k / PAGE_SLOTS) as usize).cloned().flatten()
    }
}

pub(super) static HEAPS: RwLock<Vec<Heap>> = RwLock::new(Vec::new());
pub(super) static NEXT_HEAP_GENERATION: AtomicU64 = AtomicU64::new(0);
pub(super) static HEAP_LIFETIMES: Mutex<()> = Mutex::new(());

pub(in crate::hle::d3d12x) type HeapLifetimeGuard = std::sync::MutexGuard<'static, ()>;

/// Exclude final descriptor-heap `Release` while an exact heap generation is turned into
/// strong native owners. This is separate from the descriptor-write gate: hooks keep that gate
/// across driver calls which may temporarily release a heap.
pub(in crate::hle::d3d12x) fn lock_lifetime() -> Option<HeapLifetimeGuard> {
    super::super::vram::srv_tracking_enabled().then(|| HEAP_LIFETIMES.lock().unwrap())
}

/// Memory for a heap of `bytes` from the title's allocation hook – where the title expects the
/// heap then. Only what descriptor tables can address (window 0) and is committed; anything else
/// goes back to the title.
unsafe fn title_memory(u: &crate::gpu::uma::Uma, bytes: usize) -> Option<usize> {
    use crate::hle::kernelx::{runtime_alloc, runtime_free, D3D_DESCRIPTOR_HEAP};
    let p = runtime_alloc(bytes, D3D_DESCRIPTOR_HEAP)?;
    let readable = crate::gpu::shader::readable(p, bytes);
    if title_memory_fits(u, p, bytes, readable) {
        return Some(p);
    }
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        let (free, largest) = u.sparse_free_in(0);
        crate::xlog_warn!(
            "console descriptor heap: the title's memory {p:#x} ({bytes:#x} bytes) not used (window {:?}, committed {readable}; window 0 has {} MB free, {} MB at most in one run)",
            u.window_of(p),
            free >> 20,
            largest >> 20
        );
    }
    runtime_free(p, D3D_DESCRIPTOR_HEAP);
    None
}

/// Whether the title's `[p, p + bytes)` can hold a heap's slots: committed (`readable`) and all
/// in window 0. A descriptor table is a 32-bit address, high half 0, which shaders and
/// `words_at` read in window 0 – at `base + (p as u32)`. In another window the tables would name
/// other bytes, and the substitute heap the title then gets does not start at its memory (a
/// retail game asserts that it does).
pub(super) fn title_memory_fits(u: &crate::gpu::uma::Uma, p: usize, bytes: usize, readable: bool) -> bool {
    readable && bytes > 0 && u.window_of(p) == Some(0) && p.checked_add(bytes - 1).is_some_and(|e| u.window_of(e) == Some(0))
}

/// PC samplers of a console sampler heap of `n` slots:
/// - unhosted shader-visible PC heap (`pc_visible == true`): 2048 (`[0..1024)` standard,
///   `[1024..2048)` mirrored comparison);
/// - CPU-only or shared-mirror PC heap (`pc_visible == false`): `2 * n` (`[0..n)` standard,
///   `[n..2*n)` mirrored comparison).
pub fn pc_samplers(n: u32, pc_visible: bool) -> u32 {
    if pc_visible {
        n.max(D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE)
    } else {
        n.saturating_mul(2)
    }
}

/// Descriptor stride between a sampler slot's standard descriptor and its mirrored comparison
/// descriptor in a PC sampler heap (`1024` for unhosted shader-visible 2048-slot heaps, `n` for
/// CPU-only / shared-mirror `2 * n`-slot heaps).
pub fn sampler_cmp_stride(n: u32, pc_visible: bool) -> u32 {
    if pc_visible {
        GLOBAL_SAMPLER_HALF
    } else {
        n
    }
}

/// Half-open console slot range `[lo, hi)` that has a non-overlapping, in-bounds mirrored
/// comparison descriptor at `k + sampler_cmp_stride(n, pc_visible)` inside the heap's own PC
/// sampler heap (`pc_samplers(n, pc_visible)` descriptors total).
///
/// - CPU-only / shared-mirror heaps (`pc_visible == false`, `2 * n` descriptors, stride `n`):
///   `[0, n)` (all `n` slots mirrored at `[n, 2 * n)`).
/// - Unhosted shader-visible heaps (`pc_visible == true`, `n.max(2048)` descriptors, stride `1024`):
///   - `n <= 1024`: `[0, n)` mirrored at `[1024, 1024 + n)`.
///   - `n > 1024`: strictly caps mirrored slots so `k + 1024 >= n` (never overwrites a live
///     standard slot `[0, n)`) AND `k + 1024 < pc_n` (never writes out of bounds):
///     `[n - 1024, 1024)` (empty when `n >= 2048`).
pub fn sampler_cmp_range(n: u32, pc_visible: bool) -> (u32, u32) {
    let pc_n = pc_samplers(n, pc_visible);
    let stride = sampler_cmp_stride(n, pc_visible);
    let lo = if pc_visible { n.saturating_sub(stride) } else { 0 };
    let hi = n.min(stride).min(pc_n.saturating_sub(stride));
    if lo < hi { (lo, hi) } else { (lo, lo) }
}

/// First PC sampler descriptor index in `[0, pc_samplers(n, pc_visible))` that belongs to the
/// comparison-mirror tail for `zero_samplers` initialization (every live standard slot `[0, n)`
/// gets the standard zero sampler; `[split, pc_n)` gets the comparison zero sampler).
pub fn sampler_zero_split(n: u32, pc_visible: bool) -> u32 {
    if pc_visible {
        n.max(GLOBAL_SAMPLER_HALF)
    } else {
        n
    }
}

/// Number of contiguous sampler slots starting at `s` that have valid mirrored comparison
/// descriptors at `s.pc_uav`.
pub fn sampler_cmp_remaining(s: &Slot) -> u32 {
    if !s.sampler || s.pc_uav == 0 {
        return 0;
    }
    if s.shared_srv != 0 {
        return s.remaining;
    }
    let heaps = HEAPS.read().unwrap();
    heaps
        .iter()
        .find(|h| h.generation == s.generation && h.sampler)
        .map_or(0, |h| {
            let (lo, hi) = sampler_cmp_range(h.n, h.pc_gpu != 0);
            if s.k >= lo && s.k < hi {
                (hi - s.k).min(s.remaining)
            } else {
                0
            }
        })
}

/// Non-overlapping, in-bounds comparison-sampler mirror span `(count, dst_cmp_cpu, src_cmp_cpu)`
/// to copy alongside a `run`-slot standard sampler copy from `s` to `d`.
pub fn sampler_cmp_copy_span(d: &Slot, s: &Slot, run: u32) -> Option<(u32, u64, u64)> {
    if !d.sampler || !s.sampler || run == 0 {
        return None;
    }
    if d.shared_srv != 0 && s.shared_srv != 0 {
        if d.pc_uav == 0 || s.pc_uav == 0 {
            return None;
        }
        let n = run.min(d.remaining).min(s.remaining);
        return (n > 0).then_some((n, d.pc_uav, s.pc_uav));
    }
    let heaps = HEAPS.read().unwrap();
    let span_of = |slot: &Slot| -> Option<(u32, u32, u64, u32, u32)> {
        let h = heaps.iter().find(|h| h.generation == slot.generation && h.sampler)?;
        if h.pc_cpu == 0 {
            return None;
        }
        let (lo, hi) = sampler_cmp_range(h.n, h.pc_gpu != 0);
        let off_lo = lo.saturating_sub(slot.k).min(run);
        let off_hi = hi.saturating_sub(slot.k).min(slot.remaining).min(run);
        (off_lo < off_hi).then_some((off_lo, off_hi, h.pc_cpu, h.sampler_cmp_stride(), h.inc))
    };
    let (d_lo, d_hi, d_cpu, d_stride, d_inc) = span_of(d)?;
    let (s_lo, s_hi, s_cpu, s_stride, s_inc) = span_of(s)?;
    let lo = d_lo.max(s_lo);
    let hi = d_hi.min(s_hi);
    if lo >= hi {
        return None;
    }
    let d_base = d_cpu + ((d.k + lo + d_stride) as u64) * (d_inc as u64);
    let s_base = s_cpu + ((s.k + lo + s_stride) as u64) * (s_inc as u64);
    Some((hi - lo, d_base, s_base))
}

/// `obj` is a PC heap from `pc_cpu` / `pc_gpu` (increment `inc`; `pc_gpu` 0 when not shader
/// visible) with 2·`n` view descriptors or `n` samplers: give it `n` console slots in
/// unified memory. `shared`: its views go to the shared heap (`shared_heap`), a page at a
/// time as slots are used; `visible`: what the title asked for. `pc_cpu` 0 (views in the shared
/// heap, after `own_pages`): the heap's own descriptors come a page at a time too.
pub fn register(obj: usize, n: u32, pc_cpu: u64, pc_gpu: u64, inc: u32, sampler: bool, shared: bool, visible: bool) -> bool {
    let Some(u) = crate::gpu::uma::get() else { return false };
    let Some(bytes) = n.max(1).checked_mul(if sampler { SAMPLER_SLOT } else { SLOT }) else { return false };
    // Descriptor tables are 32-bit console addresses (high dword 0): must live in window 0.
    // On the sparse-window path, `sparse::alloc_in(0, ...)` commits fresh zeroed pages so we
    // avoid touching unused pages with `write_bytes` (which would mark them dirty for write-watch).
    let (p, memory) = if let Some(p) = unsafe { title_memory(u, bytes as usize) } {
        (p as *mut u8, Memory::Title)
    } else if u.is_sparse_window(0) {
        let Some((addr, _)) = (unsafe { super::super::sparse::alloc_in(0, bytes as usize, 256) }) else {
            return false;
        };
        (addr as *mut u8, Memory::Sparse)
    } else {
        let Some(p) = u.alloc_in(0, bytes as usize, 256) else { return false };
        unsafe { std::ptr::write_bytes(p, 0, bytes as usize) };
        (p, Memory::Uma)
    };
    {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
            crate::xlog_info!(
                "console descriptor heap {obj:#x}: {n} {} slots at {} {:#x}, {}",
                if sampler { "sampler" } else { "view" },
                match memory {
                    Memory::Sparse => "sparse VRAM",
                    Memory::Uma => "UMA",
                    Memory::Title => "the title's memory",
                },
                p as usize - u.base(),
                if visible { "shader visible" } else { "CPU only" }
            );
        }
    }
    let pages = if shared && !sampler && GLOBAL.lock().unwrap().is_some() {
        vec![UNMAPPED; n.div_ceil(PAGE_SLOTS).max(1) as usize]
    } else if shared && sampler && GLOBAL_SAMPLER.lock().unwrap().is_some() {
        vec![UNMAPPED; n.div_ceil(SAMPLER_PAGE_SLOTS).max(1) as usize]
    } else {
        Vec::new()
    };
    let own = if pc_cpu == 0 && !sampler { vec![None; pages.len()] } else { Vec::new() };
    let generation = NEXT_HEAP_GENERATION.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    HEAPS.write().unwrap().push(Heap { generation, obj, shadow: p as usize, n, pc_cpu, pc_gpu, inc, sampler, pages, own, visible, memory });
    true
}

/// Whether a view heap in the shared heap can take its own descriptors a page at a time: its PC
/// heap then needs none of them (`register` with `pc_cpu` 0).
pub fn own_pages() -> bool {
    crate::gpu::uma::get().is_some() && cpu_pages::prepare()
}

/// Tests: pages of own descriptors the heaps hold, and PC heaps made for them.
#[cfg(test)]
pub fn own_counts() -> (usize, usize) {
    cpu_pages::counts()
}

/// Slots from `s` on whose own descriptors lie one after the other (`Slot::pc_srv`).
pub fn own_run(s: &Slot) -> u32 {
    if s.sampler {
        s.remaining
    } else {
        PAGE_SLOTS - s.k % PAGE_SLOTS
    }
}

/// The heap object was released for good: its slots go back to unified memory.
pub fn unregister(obj: usize) {
    if let Some(h) = take(obj) {
        free(h);
    }
}

/// A heap removed by `take`; its backing storage remains live until `free`.
pub struct Taken(pub(super) Heap);

/// Stop finding a heap by object address without freeing memory the object may still use.
pub fn take(obj: usize) -> Option<Taken> {
    let heap = detach(obj)?;
    super::super::vram::forget_srv_heap(heap.generation);
    Some(Taken(heap))
}

fn detach(obj: usize) -> Option<Heap> {
    let mut heaps = HEAPS.write().unwrap();
    heaps.iter().position(|h| h.obj == obj).map(|i| heaps.swap_remove(i))
}

pub(in crate::hle::d3d12x) fn generation(obj: usize) -> Option<u64> {
    HEAPS.read().unwrap().iter().find(|heap| heap.obj == obj).map(|heap| heap.generation)
}

/// Detach bookkeeping before the native object can die. The caller holds `HEAP_LIFETIMES`, so
/// cleanup must not wait for the descriptor-write gate (a reentrant temporary Release may hold
/// that gate while waiting here).
pub(in crate::hle::d3d12x) fn take_after_release(obj: usize, generation: Option<u64>, lifetime: Option<&HeapLifetimeGuard>) -> Option<Taken> {
    let mut heaps = HEAPS.write().unwrap();
    let heap = heaps.iter().position(|h| h.obj == obj && Some(h.generation) == generation).map(|i| heaps.swap_remove(i))?;
    drop(heaps);
    super::super::vram::forget_srv_heap_after_release(heap.generation, lifetime);
    Some(Taken(heap))
}

/// Return a taken heap's slots and shadow memory after its native object is gone.
pub fn free(Taken(h): Taken) {
    for (p, &f) in h.pages.iter().enumerate().filter(|&(_, &f)| f != UNMAPPED) {
        if h.sampler {
            release_global_sampler(f, sampler_page_descriptors(h.n, p as u32));
        } else {
            release_global(f, page_descriptors(h.n, p as u32));
            PAGES_PLACED.fetch_sub(1, Relaxed);
        }
    }
    match h.memory {
        Memory::Sparse => {
            unsafe { super::super::sparse::free(h.shadow) };
        }
        Memory::Uma => {
            if let Some(u) = crate::gpu::uma::get() {
                u.free(h.shadow);
            }
        }
        Memory::Title => unsafe { crate::hle::kernelx::runtime_free(h.shadow, crate::hle::kernelx::D3D_DESCRIPTOR_HEAP) },
    }
}

/// Whether heap `obj` holds samplers, and the 32-bit console address of its slots.
pub fn base(obj: usize) -> Option<(bool, u32)> {
    HEAPS.read().unwrap().iter().find(|h| h.obj == obj).map(|h| (h.sampler, h.shadow as u32))
}

/// Start of the console slots of heap `obj` (CPU handle = GPU handle on the console).
pub fn start(obj: usize) -> Option<u64> {
    HEAPS.read().unwrap().iter().find(|h| h.obj == obj).map(|h| h.shadow as u64)
}

/// Shader-visible PC GPU descriptor handle for the SRV (or sampler) at a console descriptor handle.
pub fn pc_gpu_handle(handle: u64) -> Option<u64> {
    if handle == 0 {
        return None;
    }
    let full = if handle < (1u64 << 32) {
        crate::gpu::uma::get().map(|u| u.base() as u64 + handle)?
    } else {
        handle
    };
    let s = slot(full)?;
    if s.sampler {
        let heaps = HEAPS.read().unwrap();
        let h = heaps.iter().find(|h| full >= h.shadow as u64 && full < (h.shadow + (h.n * h.slot_bytes()) as usize) as u64)?;
        return (h.pc_gpu != 0).then(|| h.pc_gpu + (s.k * h.inc) as u64);
    }
    if s.shared_srv != 0 {
        let g = GLOBAL.lock().unwrap();
        let g = g.as_ref()?;
        return Some(g.gpu + s.index as u64 * g.inc as u64);
    }
    let heaps = HEAPS.read().unwrap();
    let h = heaps.iter().find(|h| full >= h.shadow as u64 && full < (h.shadow + (h.n * h.slot_bytes()) as usize) as u64)?;
    (h.pc_gpu != 0).then(|| h.pc_gpu + (2 * s.k * h.inc) as u64)
}

const PC_TABLE_MAX: u32 = 8;

/// Collect up to `PC_TABLE_MAX` contiguous non-zero source CPU descriptor handles starting at
/// console slot `start_k` (out of `heap_slots`), stopping at the first unpopulated slot.
fn pc_table_collect_srcs(
    start_k: u32,
    heap_slots: u32,
    mut own_cpu: impl FnMut(u32) -> u64,
) -> ([u64; PC_TABLE_MAX as usize], u32) {
    let mut srcs = [0u64; PC_TABLE_MAX as usize];
    let avail = heap_slots.saturating_sub(start_k).min(PC_TABLE_MAX);
    let mut count = 0u32;
    for j in 0..avail {
        let cpu = own_cpu(start_k + j);
        if cpu == 0 {
            break;
        }
        srcs[j as usize] = cpu;
        count += 1;
    }
    (srcs, count)
}

/// Reserve `count` contiguous stride-1 slots inside `[ring_base, ring_base + ring_len)`.
fn pc_table_ring_advance(
    ring_base: u32,
    ring_len: u32,
    cur: &std::sync::atomic::AtomicU32,
    count: u32,
) -> u32 {
    let pos = cur.fetch_add(count, Ordering::Relaxed) % (ring_len - PC_TABLE_MAX);
    ring_base + pos
}

/// Shader-visible PC GPU descriptor table handle for native PC DXIL pipelines.
///
/// UCL's shared view heap interleaves SRV/UAV at stride 2 (`2*k`, `2*k+1`) for RDNA2-translated
/// shaders, whereas native PC DXIL descriptor tables (`SetGraphicsRootDescriptorTable`) expect
/// contiguous stride-1 descriptors (`base + 0, base + 1, ...`). For view tables this compacts up
/// to `PC_TABLE_MAX` contiguous console slots (`own_cpu(k + j)`) into a dedicated ring inside
/// `GLOBAL`. For sampler tables it returns the handle in `GLOBAL_SAMPLER` when hosted there.
pub unsafe fn pc_gpu_table_handle(handle: u64) -> Option<u64> {
    const PC_TABLE_RING_SLOTS: u32 = 524_288;
    static PC_RING_BASE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
    static PC_RING_LEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static PC_RING_CUR: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    if handle == 0 {
        return None;
    }
    if !super::super::real::embedded_dxil_active() {
        return pc_gpu_handle(handle);
    }
    let full = if handle < (1u64 << 32) {
        crate::gpu::uma::get().map(|u| u.base() as u64 + handle)?
    } else {
        handle
    };
    let s = slot(full)?;
    if s.sampler {
        if s.shared_srv != 0 {
            let gs = GLOBAL_SAMPLER.lock().unwrap();
            if let Some(g) = gs.as_ref() {
                let base_gpu = g.heap.GetGPUDescriptorHandleForHeapStart().ptr;
                return Some(base_gpu + s.index as u64 * g.inc as u64);
            }
        }
        let heaps = HEAPS.read().unwrap();
        let h = heaps.iter().find(|h| full >= h.shadow as u64 && full < (h.shadow + (h.n * h.slot_bytes()) as usize) as u64)?;
        return (h.pc_gpu != 0).then(|| h.pc_gpu + (s.k * h.inc) as u64);
    }

    // Collect up to PC_TABLE_MAX contiguous source CPU handles (`pc_srv`) from the console heap.
    let mut owner_pages = Vec::new();
    let (srcs, count) = {
        let heaps = HEAPS.read().unwrap();
        let h = heaps.iter().find(|h| full >= h.shadow as u64 && full < (h.shadow + (h.n * h.slot_bytes()) as usize) as u64)?;
        pc_table_collect_srcs(s.k, h.n, |slot_idx| {
            let cpu = h.own_cpu(slot_idx);
            if cpu != 0 {
                if let Some(Some(page)) = h.own.get((slot_idx / PAGE_SLOTS) as usize) {
                    owner_pages.push(page.clone());
                }
            }
            cpu
        })
    };
    if count == 0 {
        return pc_gpu_handle(handle);
    }

    let (dev, g_cpu, g_gpu, g_inc, ring_base, ring_len) = {
        let mut guard = GLOBAL.lock().unwrap();
        let g = guard.as_mut()?;
        let mut base = PC_RING_BASE.load(Ordering::Acquire);
        let mut len = PC_RING_LEN.load(Ordering::Acquire);
        if base == u32::MAX {
            let avail_global = g.cap.saturating_sub(g.next);
            let want = PC_TABLE_RING_SLOTS.min(avail_global / 2);
            if want >= PC_TABLE_MAX * 2 {
                base = g.next;
                g.next += want;
                len = want;
                PC_RING_LEN.store(len, Ordering::Release);
                PC_RING_BASE.store(base, Ordering::Release);
            } else {
                return Some(g.gpu + s.index as u64 * g.inc as u64);
            }
        }
        (g.dev.clone(), g.cpu, g.gpu, g.inc, base, len)
    };

    let dst_idx = pc_table_ring_advance(ring_base, ring_len, &PC_RING_CUR, count);
    for j in 0..count {
        let dst = g_cpu + (dst_idx + j) as u64 * g_inc as u64;
        copy_views(&dev, 1, dst, srcs[j as usize]);
    }
    drop(owner_pages);
    Some(g_gpu + dst_idx as u64 * g_inc as u64)
}

/// A console slot: where its descriptor goes and its PC descriptors.
#[derive(Clone, Copy, Debug)]
pub struct Slot {
    pub(in crate::hle::d3d12x) generation: u64,
    pub at: usize,
    /// views: PC heap index of the SRV (the UAV is at + 1); samplers: of the sampler
    pub index: u32,
    /// PC CPU handles of the SRV / UAV where views are made (the title's heap)
    pub pc_srv: u64,
    pub pc_uav: u64,
    /// PC GPU handle of the UAV (0: heap not shader visible)
    pub pc_gpu_uav: u64,
    pub sampler: bool,
    /// CPU handle of the SRV in the shared heap (0: the heap is not in it)
    pub shared_srv: u64,
    /// the slot's number in its heap
    pub k: u32,
    /// slots from this one through the end of its heap
    pub remaining: u32,
}

/// Strong ownership and the exact handles of one view slot. Holding this value only proves CPU
/// object lifetime; a consumer must separately prove queue quiescence, take the descriptor-write
/// gate, and revalidate the tracked logical generation and words before mutating descriptors.
#[allow(dead_code)]
pub(in crate::hle::d3d12x) struct ViewSlotLease {
    pub pc_srv: u64,
    pub shared_srv: u64,
    pub index: u32,
    pub(super) _device: ID3D12Device,
    _source_heap: ID3D12DescriptorHeap,
    _source_page: Option<std::sync::Arc<cpu_pages::Page>>,
    _shared_heap: Option<ID3D12DescriptorHeap>,
}

impl ViewSlotLease {
    pub(in crate::hle::d3d12x) fn device(&self) -> &ID3D12Device {
        &self._device
    }
}

/// Lease the native objects behind one exact heap generation and slot. All arithmetic and both
/// CPU handles are checked while `HEAPS` (and, for a shared slot, `GLOBAL`) still identify that
/// generation. Driver calls happen only after allocator locks have been dropped.
#[allow(dead_code)]
pub(in crate::hle::d3d12x) fn lease_view_slot(generation: u64, k: u32, pc_srv: u64, shared_srv: u64, index: u32) -> Option<ViewSlotLease> {
    let _lifetime = lock_lifetime()?;
    let (source_raw, source_page, shared_index) = {
        let heaps = HEAPS.read().unwrap();
        let h = heaps.iter().find(|h| h.generation == generation && !h.sampler && k < h.n)?;
        let local_index = k.checked_mul(2)?;
        if h.own_cpu(k) != pc_srv {
            return None;
        }
        let shared_index = if h.pages.is_empty() {
            if shared_srv != 0 || index != local_index {
                return None;
            }
            None
        } else {
            let first = *h.pages.get((k / PAGE_SLOTS) as usize)?;
            if first == UNMAPPED {
                return None;
            }
            Some(first.checked_add(2 * (k % PAGE_SLOTS))?)
        };
        (h.obj as *mut std::ffi::c_void, h.own_page(k), shared_index)
    };
    let shared_raw = if let Some(expected_index) = shared_index {
        let global = GLOBAL.lock().unwrap();
        let global = global.as_ref()?;
        if expected_index.checked_add(1)? >= global.cap
            || index != expected_index
            || shared_srv != global.cpu.checked_add(expected_index as u64 * global.inc as u64)?
        {
            return None;
        }
        Some((global.dev.as_raw(), global.heap.as_raw()))
    } else {
        None
    };
    // The lifetime gate prevents source final Release, and process-global heaps are never
    // replaced. Invoke COM only after allocator mutexes have been dropped.
    let source_heap = unsafe { ID3D12DescriptorHeap::from_raw_borrowed(&source_raw)?.clone() };
    // The strong source owner now prevents native final Release. Leave the non-reentrant gate
    // before any fallible COM work so an error or unwind can drop that owner through our hooked
    // Release without trying to reacquire a gate this thread still holds.
    drop(_lifetime);
    let (device, shared_heap) = if let Some((device_raw, heap_raw)) = shared_raw {
        let device = unsafe { ID3D12Device::from_raw_borrowed(&device_raw)?.clone() };
        let heap = unsafe { ID3D12DescriptorHeap::from_raw_borrowed(&heap_raw)?.clone() };
        (device, Some(heap))
    } else {
        let mut device = None;
        unsafe { source_heap.GetDevice(&mut device).ok()? };
        (device?, None)
    };
    Some(ViewSlotLease { pc_srv, shared_srv, index, _device: device, _source_heap: source_heap, _source_page: source_page, _shared_heap: shared_heap })
}

fn finish_view_slot(h: &Heap, k: u32, page: Option<(u32, u32)>) -> Slot {
    let uav = ((2 * k + 1) * h.inc) as u64;
    let shared = page.and_then(|(first, k0)| {
        let g = GLOBAL.lock().unwrap();
        let g = g.as_ref()?;
        let i = first + 2 * (k - k0);
        Some((i, g.gpu + (i as u64 + 1) * g.inc as u64, g.cpu + i as u64 * g.inc as u64))
    });
    // A heap meant for the shared heap whose page found no room there: lists bind only the
    // shared heap, where 2k is another heap's view, a memory window's raw UAV (k from 2 to 9) or
    // past the heap's end; its T#s name the null views at 0 / 1 instead, and nothing is copied.
    let own = if h.pages.is_empty() { (2 * k, if h.pc_gpu == 0 { 0 } else { h.pc_gpu + uav }, 0) } else { (0, 0, 0) };
    let (index, pc_gpu_uav, shared_srv) = shared.unwrap_or(own);
    Slot { generation: h.generation, at: h.shadow + (k * SLOT) as usize, index, pc_srv: h.own_cpu(k), pc_uav: h.own_cpu(k) + h.inc as u64, pc_gpu_uav, sampler: false, shared_srv, k, remaining: h.n - k }
}

/// The slot behind a console CPU handle (None: not one of UCL's console heaps). A view slot
/// of a heap in the shared heap gets its page's place there now if the page has none yet; one
/// whose page finds no room there gets index 0, the null SRV / UAV pair.
pub fn slot(cpu: u64) -> Option<Slot> {
    if inc_desc_sweep_enabled() {
        try_drain_global_retired_incremental();
    } else {
        drain_global_retired();
    }
    let find = |heaps: &[Heap]| heaps.iter().position(|h| cpu >= h.shadow as u64 && cpu < (h.shadow + (h.n * h.slot_bytes()) as usize) as u64);
    // Read-only fast path: common lookups on already-mapped pages take only a shared reader lock
    // and never contend with other descriptor lookups across worker threads.
    {
        let heaps = HEAPS.read().unwrap();
        let idx = find(&heaps)?;
        let h = &heaps[idx];
        let k = ((cpu - h.shadow as u64) / h.slot_bytes() as u64) as u32;
        if !h.sampler {
            let page_idx = (k / PAGE_SLOTS) as usize;
            let own_ready = h.own.is_empty() || h.own.get(page_idx).is_some_and(Option::is_some);
            if own_ready {
                if h.pages.is_empty() {
                    return Some(finish_view_slot(h, k, None));
                }
                if let Some(&first) = h.pages.get(page_idx) {
                    if first != UNMAPPED {
                        return Some(finish_view_slot(h, k, Some((first, (k / PAGE_SLOTS) * PAGE_SLOTS))));
                    }
                }
            }
        } else if h.pages.is_empty() {
            return Some(Slot {
                generation: h.generation,
                at: h.shadow + (k * SAMPLER_SLOT) as usize,
                index: sampler_unmapped_index(false, k),
                pc_srv: h.pc_cpu + (k as u64) * (h.inc as u64),
                pc_uav: h.own_cmp_cpu(k),
                pc_gpu_uav: 0,
                sampler: true,
                shared_srv: 0,
                k,
                remaining: h.n - k,
            });
        } else if let Some(&first) = h.pages.get((k / SAMPLER_PAGE_SLOTS) as usize) {
            if first != UNMAPPED {
                let k0 = (k / SAMPLER_PAGE_SLOTS) * SAMPLER_PAGE_SLOTS;
                let shared = {
                    let g = GLOBAL_SAMPLER.lock().unwrap();
                    g.as_ref().map(|g| {
                        let i = first + (k - k0);
                        (i, g.cpu + i as u64 * g.inc as u64)
                    })
                };
                let (index, shared_srv) = shared.unwrap_or_else(|| (sampler_unmapped_index(true, k), 0));
                return Some(Slot {
                    generation: h.generation,
                    at: h.shadow + (k * SAMPLER_SLOT) as usize,
                    index,
                    pc_srv: h.pc_cpu + (k as u64) * (h.inc as u64),
                    pc_uav: h.own_cmp_cpu(k),
                    pc_gpu_uav: 0,
                    sampler: true,
                    shared_srv,
                    k,
                    remaining: h.n - k,
                });
            }
        }
    }
    let mut heaps = HEAPS.write().unwrap();
    let mut idx = find(&heaps)?;
    // (pages are made with no lock held; another thread may take them all before this one is back)
    loop {
        let k = ((cpu - heaps[idx].shadow as u64) / heaps[idx].slot_bytes() as u64) as u32;
        if heaps[idx].want_own(k) {
            break;
        }
        drop(heaps);
        cpu_pages::refill();
        heaps = HEAPS.write().unwrap();
        idx = find(&heaps)?;
    }
    let k = ((cpu - heaps[idx].shadow as u64) / heaps[idx].slot_bytes() as u64) as u32;
    if heaps[idx].sampler {
        let h = &mut heaps[idx];
        let shared = sampler_page_of(h, k).and_then(|(first, k0)| {
            let g = GLOBAL_SAMPLER.lock().unwrap();
            let g = g.as_ref()?;
            let i = first + (k - k0);
            Some((i, g.cpu + i as u64 * g.inc as u64))
        });
        // If this sampler heap is hosted in `GLOBAL_SAMPLER` (`!h.pages.is_empty()`), an exhausted
        // shared heap must map overflowed slots to reserved zero-sampler slot 0 rather than
        // aliasing unrelated heap entries at local index `k`.
        let (index, shared_srv) = shared.unwrap_or_else(|| (sampler_unmapped_index(!h.pages.is_empty(), k), 0));
        return Some(Slot {
            generation: h.generation,
            at: h.shadow + (k * SAMPLER_SLOT) as usize,
            index,
            pc_srv: h.pc_cpu + (k as u64) * (h.inc as u64),
            pc_uav: h.own_cmp_cpu(k),
            pc_gpu_uav: 0,
            sampler: true,
            shared_srv,
            k,
            remaining: h.n - k,
        });
    }
    let drain_seq = GLOBAL_DRAIN_SEQ.load(Acquire);
    let page = page_of(&mut heaps[idx], k);
    if page.is_none() && !heaps[idx].pages.is_empty() {
        // Check `GLOBAL_RETIRED` before `GLOBAL_DRAIN_SEQ` (reverse of the Release order in
        // `drain_global_retired_with`): observing `GLOBAL_RETIRED == false` guarantees the
        // preceding `GLOBAL_DRAIN_SEQ` increment is visible.
        if GLOBAL_RETIRED.load(Acquire) {
            let generation = heaps[idx].generation;
            drop(heaps);
            let drained = drain_global_retired_since(drain_seq);
            heaps = HEAPS.write().unwrap();
            let i = find(&heaps)?;
            // (another heap is there now: `k` is not its slot, and it may be a sampler heap)
            if heaps[i].generation != generation {
                drop(heaps);
                return slot(cpu);
            }
            let h = &mut heaps[i];
            let page = if drained || GLOBAL_DRAIN_SEQ.load(Acquire) != drain_seq { page_of(h, k) } else { None };
            return Some(finish_view_slot(h, k, page));
        }
        if GLOBAL_DRAIN_SEQ.load(Acquire) != drain_seq {
            let page = page_of(&mut heaps[idx], k);
            return Some(finish_view_slot(&heaps[idx], k, page));
        }
    }
    Some(finish_view_slot(&heaps[idx], k, page))
}

#[cfg(test)]
mod pc_table_handle_tests {
    use super::*;

    #[test]
    fn pc_gpu_table_handle_zero_and_xsx_bypass_match_pc_gpu_handle() {
        assert!(!crate::hle::d3d12x::real::embedded_dxil_active());
        unsafe {
            assert_eq!(pc_gpu_table_handle(0), None);
            assert_eq!(pc_gpu_table_handle(0x1234_5678_9ABC), pc_gpu_handle(0x1234_5678_9ABC));
        }
    }

    #[test]
    fn pc_table_compaction_packs_stride2_into_contiguous_stride1_ring_slots() {
        // Simulate a stride-2 source heap (slot k -> base + 2*k*32), with a gap at slot 5.
        let own_cpu = |k: u32| -> u64 {
            if k == 5 { 0 } else { 0x1000 + (2 * k as u64) * 32 }
        };
        let (srcs, count) = pc_table_collect_srcs(2, 32, own_cpu);
        assert_eq!(count, 3, "must stop at first unpopulated slot (k=5)");
        assert_eq!(&srcs[..3], &[0x1000 + 4 * 32, 0x1000 + 6 * 32, 0x1000 + 8 * 32]);

        // Clamp to PC_TABLE_MAX (8) when more than 8 contiguous slots exist.
        let (srcs_full, count_full) = pc_table_collect_srcs(6, 32, own_cpu);
        assert_eq!(count_full, PC_TABLE_MAX);
        assert_eq!(srcs_full[0], 0x1000 + 12 * 32);
        assert_eq!(srcs_full[7], 0x1000 + 26 * 32);

        // Ring allocator yields contiguous stride-1 bases and wraps strictly within [base, base + len - PC_TABLE_MAX).
        let cur = std::sync::atomic::AtomicU32::new(0);
        let ring_base = 1000;
        let ring_len = 24; // usable span = 16
        let a = pc_table_ring_advance(ring_base, ring_len, &cur, 3);
        let b = pc_table_ring_advance(ring_base, ring_len, &cur, 5);
        let c = pc_table_ring_advance(ring_base, ring_len, &cur, 8);
        let d = pc_table_ring_advance(ring_base, ring_len, &cur, 4);
        assert_eq!(a, 1000);
        assert_eq!(b, 1003);
        assert_eq!(c, 1008);
        assert_eq!(d, 1000, "16 % 16 wraps back to ring_base");
        for idx in [a, b, c, d] {
            assert!(idx >= ring_base && idx + PC_TABLE_MAX <= ring_base + ring_len);
        }
    }
}

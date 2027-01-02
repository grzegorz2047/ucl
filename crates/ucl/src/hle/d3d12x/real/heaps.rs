//! The title's memory heaps, and the blocks of unified memory that stand for them.
use super::*;

/// D3D12_HEAP_FLAGS the PC knows: SHARED 0x1, DENY_BUFFERS 0x4, ALLOW_DISPLAY 0x8,
/// SHARED_CROSS_ADAPTER 0x20, DENY_RT_DS_TEXTURES 0x40, DENY_NON_RT_DS_TEXTURES 0x80, then
/// 0x100 … 0x2000 (HARDWARE_PROTECTED … TOOLS_USE_MANUAL_WRITE_TRACKING); 0x2 and 0x10 are
/// the console's (game B: 0xC2)
const PC_HEAP_FLAGS: u32 = 0x3FED;

/// CreateHeap(desc, riid, heap): a console description the PC refuses (console flags in the
/// high bits, alignments other than 64 KiB / 4 MiB, console heap types – game B's distance
/// field atlas heap) is made the PC's way: known flags only, the alignment the PC has that
/// covers it, an unknown type as DEFAULT. Logged with the console's values.
pub(in crate::hle::d3d12x) unsafe extern "system" fn dev_create_heap(this: *mut c_void, desc: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let hr = dev_create_heap_pc(this, desc, riid, ppv);
    if hr >= 0 {
        super::super::submit_stalls::heap_made(desc);
        note_heap_uma(desc, ppv);
        note_tracked_heap(this, desc, ppv);
    }
    if hr >= 0 || desc == 0 || !crate::gpu::shader::readable(desc, std::mem::size_of::<D3D12_HEAP_DESC>()) {
        return hr;
    }
    let mut d: D3D12_HEAP_DESC = std::ptr::read_unaligned(desc as *const D3D12_HEAP_DESC);
    let orig = (d.SizeInBytes, d.Properties.Type.0, d.Alignment, d.Flags.0);
    d.Flags = D3D12_HEAP_FLAGS(d.Flags.0 & PC_HEAP_FLAGS as i32);
    d.Alignment = if d.Alignment <= 0x1_0000 { 0 } else { D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT as u64 };
    if !(1..=5).contains(&d.Properties.Type.0) {
        d.Properties = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    }
    d.SizeInBytes = d.SizeInBytes.div_ceil(0x1_0000) * 0x1_0000;
    let hr2 = dev_create_heap_pc(this, &d as *const _ as usize, riid, ppv);
    if hr2 >= 0 {
        super::super::submit_stalls::heap_made(&d as *const _ as usize);
        note_heap_uma(desc, ppv);
        note_tracked_heap(this, &d as *const _ as usize, ppv);
    }
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::xlog_info!(
            "D3D12.X: CreateHeap({:#x} bytes, type {}, alignment {:#x}, flags {:#x}) refused ({hr:#x}); as type {}, alignment {:#x}, flags {:#x}: {hr2:#x}",
            orig.0, orig.1, orig.2, orig.3, d.Properties.Type.0, d.Alignment, d.Flags.0
        );
    }
    hr2
}

pub(in crate::hle::d3d12x) unsafe extern "system" fn dev_create_heap1(this: *mut c_void, desc: usize, session: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let hr = dev_create_heap1_pc(this, desc, session, riid, ppv);
    if hr >= 0 {
        super::super::submit_stalls::heap_made(desc);
        note_heap_uma(desc, ppv);
        note_tracked_heap(this, desc, ppv);
    }
    hr
}

#[derive(Default)]
struct TrackedHeaps {
    /// heap raw ptr -> (device raw ptr, bytes, is_video)
    by_heap: HashMap<usize, (usize, u64, bool)>,
    /// device raw ptr -> ((video_bytes, video_count), (non_default_bytes, non_default_count))
    by_dev: HashMap<usize, ((u64, u64), (u64, u64))>,
}

impl TrackedHeaps {
    fn insert(&mut self, heap: usize, dev: usize, bytes: u64, is_video: bool) {
        if heap == 0 || dev == 0 || bytes == 0 {
            return;
        }
        if let Some((old_dev, old_bytes, old_video)) = self.by_heap.insert(heap, (dev, bytes, is_video)) {
            self.sub_dev(old_dev, old_bytes, old_video);
        }
        let entry = self.by_dev.entry(dev).or_default();
        let slot = if is_video { &mut entry.0 } else { &mut entry.1 };
        slot.0 = slot.0.saturating_add(bytes);
        slot.1 = slot.1.saturating_add(1);
    }

    fn remove(&mut self, heap: usize) {
        let Some((dev, bytes, is_video)) = self.by_heap.remove(&heap) else {
            return;
        };
        self.sub_dev(dev, bytes, is_video);
    }

    fn sub_dev(&mut self, dev: usize, bytes: u64, is_video: bool) {
        if let Some(entry) = self.by_dev.get_mut(&dev) {
            let slot = if is_video { &mut entry.0 } else { &mut entry.1 };
            slot.0 = slot.0.saturating_sub(bytes);
            slot.1 = slot.1.saturating_sub(1);
            if *entry == ((0, 0), (0, 0)) {
                self.by_dev.remove(&dev);
            }
        }
    }
}

static TRACKED_HEAPS: Mutex<Option<TrackedHeaps>> = Mutex::new(None);
static TRACKED_HEAPS_ACTIVE: AtomicBool = AtomicBool::new(false);

unsafe fn note_tracked_heap(dev_raw: *mut c_void, desc: usize, ppv: *mut *mut c_void) {
    if !super::resource_calls::committed_tracking_enabled()
        || super::super::title_textures::is_own_work()
        || dev_raw.is_null()
        || desc == 0
        || ppv.is_null()
        || (*ppv).is_null()
        || !is_adopted(*ppv)
        || !crate::gpu::shader::readable(desc, std::mem::size_of::<D3D12_HEAP_DESC>())
    {
        return;
    }
    let d: D3D12_HEAP_DESC = std::ptr::read_unaligned(desc as *const D3D12_HEAP_DESC);
    if d.SizeInBytes == 0 {
        return;
    }
    let is_video = matches!(d.Properties.Type, D3D12_HEAP_TYPE_DEFAULT | D3D12_HEAP_TYPE_GPU_UPLOAD);
    TRACKED_HEAPS_ACTIVE.store(true, Ordering::Release);
    TRACKED_HEAPS
        .lock()
        .unwrap()
        .get_or_insert_with(TrackedHeaps::default)
        .insert(*ppv as usize, dev_raw as usize, d.SizeInBytes, is_video);
}

fn forget_tracked_heap(heap: usize) {
    if heap == 0 || !TRACKED_HEAPS_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    if let Some(t) = TRACKED_HEAPS.lock().unwrap().as_mut() {
        t.remove(heap);
    }
}

/// Live title-created `ID3D12Heap` bytes and counts for `device`:
/// `((video_bytes, video_count), (non_default_bytes, non_default_count))`.
pub(in crate::hle::d3d12x) fn title_heap_stats_for(device: usize) -> ((u64, u64), (u64, u64)) {
    if device == 0 || !TRACKED_HEAPS_ACTIVE.load(Ordering::Acquire) {
        return ((0, 0), (0, 0));
    }
    TRACKED_HEAPS
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|t| t.by_dev.get(&device).copied())
        .unwrap_or(((0, 0), (0, 0)))
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn note_tracked_heap_for_test(heap: usize, dev: usize, bytes: u64, is_video: bool) {
    TRACKED_HEAPS_ACTIVE.store(true, Ordering::Release);
    TRACKED_HEAPS
        .lock()
        .unwrap()
        .get_or_insert_with(TrackedHeaps::default)
        .insert(heap, dev, bytes, is_video);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn forget_tracked_heap_for_test(heap: usize) {
    forget_tracked_heap(heap);
}

struct HeapUma {
    size: usize,
    align: usize,
    /// Small explicit `D3D12_HEAP_TYPE_READBACK` heap: prefers coherent Window 3 RAM.
    prefer_coherent: bool,
    /// Small explicit `D3D12_HEAP_TYPE_UPLOAD` heap: prefers non-shadowed coherent RAM under Wine.
    prefer_coherent_upload: bool,
    /// `READBACK` or `CUSTOM + WRITE_BACK`: if backed by sparse VRAM, `COPY_DEST` buffers placed
    /// in it read back on `Map(0, NULL, ...)`.
    cpu_readback: bool,
    block: Option<usize>,
}

/// heap → its backing block (allocated lazily on the first placed buffer; sparse VRAM for
/// DEFAULT/UPLOAD/CUSTOM heaps, coherent committed window for small explicit READBACK heaps)
static HEAP_UMA: Mutex<Option<HashMap<usize, HeapUma>>> = Mutex::new(None);

/// A heap the title made that may hold buffers: a block of unified memory as large stands for
/// it. On the console every heap is memory the CPU and the GPU address alike, and console code
/// reads buffers (root descriptors, V#s) from that memory – a PC heap's buffer has a GPU
/// address only (game A's constant and vertex buffers: a heap of its own; its UI drew
/// nothing – the constants read as zero). Buffers placed in the heap are placed in the block
/// (`dev_create_placed_resource_x`); textures stay in the PC heap. The block is taken when the
/// first buffer is placed (most heaps hold textures only: a block for each filled the 2 GiB of
/// unified memory, and draws then found no room for their arguments – the image flickered);
/// none when unified memory is full (the PC heap as before).
unsafe fn note_heap_uma(desc: usize, ppv: *mut *mut c_void) {
    const DENY_BUFFERS: i32 = 0x4;
    if super::super::title_textures::is_own_work() || desc == 0 || ppv.is_null() || (*ppv).is_null() || !crate::gpu::shader::readable(desc, std::mem::size_of::<D3D12_HEAP_DESC>()) {
        return;
    }
    let d: D3D12_HEAP_DESC = std::ptr::read_unaligned(desc as *const D3D12_HEAP_DESC);
    if d.Flags.0 & DENY_BUFFERS != 0 || d.SizeInBytes == 0 || UMA_BUFFER.lock().unwrap().is_empty() {
        return;
    }
    let size = d.SizeInBytes as usize;
    let is_rb = d.Properties.Type == D3D12_HEAP_TYPE_READBACK;
    let is_upload = d.Properties.Type == D3D12_HEAP_TYPE_UPLOAD;
    let is_custom_wb = d.Properties.Type == D3D12_HEAP_TYPE_CUSTOM && d.Properties.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
    HEAP_UMA.lock().unwrap().get_or_insert_with(HashMap::new).insert(
        *ppv as usize,
        HeapUma {
            size,
            align: (d.Alignment as usize).max(0x1_0000),
            prefer_coherent: is_rb && size <= COHERENT_READBACK_MAX,
            prefer_coherent_upload: is_upload && size <= COHERENT_UPLOAD_MAX,
            cpu_readback: is_rb || is_custom_wb,
            block: None,
        },
    );
}

/// The block of unified memory standing for `heap` and whether it may hold CPU-readback buffers
/// (taken now if it has none yet; None: not a heap that takes one, or unified memory is full).
pub(super) fn heap_block(heap: usize) -> Option<(usize, bool)> {
    let (size, align, prefer_coherent, prefer_coherent_upload, cpu_readback) = {
        let g = HEAP_UMA.lock().unwrap();
        let e = g.as_ref()?.get(&heap)?;
        if let Some(p) = e.block {
            return Some((p, e.cpu_readback));
        }
        (e.size, e.align, e.prefer_coherent, e.prefer_coherent_upload, e.cpu_readback)
    };
    let u = crate::gpu::uma::get()?;
    let rounded = size.div_ceil(0x1_0000) * 0x1_0000;
    let use_coherent = (prefer_coherent && has_coherent_headroom(u, rounded))
        || (prefer_coherent_upload && crate::util::under_wine() && !u.shadowed() && has_coherent_upload_headroom(u, rounded));
    // (a heap the CPU does not read back: its pages committed on first use, `sparse::alloc_lazy` –
    // render targets, depth and GPU-written buffers the CPU never touches)
    let sparse_alloc = |size, align| unsafe {
        if cpu_readback { super::super::sparse::alloc(size, align) } else { super::super::sparse::alloc_lazy(size, align) }
    };
    let p = if !use_coherent && u.has_sparse() {
        sparse_alloc(size, align)
            .map(|(a, _)| a)
            .or_else(|| u.alloc(rounded, align).map(|a| a as usize))
    } else {
        u.alloc(rounded, align)
            .map(|a| a as usize)
            .or_else(|| u.has_sparse().then(|| sparse_alloc(size, align).map(|(a, _)| a)).flatten())
    };
    let Some(p) = p else {
        static FULL: AtomicU64 = AtomicU64::new(0);
        if FULL.fetch_add(1, Ordering::Relaxed) == 0 {
            crate::xlog_warn!(
                "D3D12.X: heap of {size:#x} bytes: unified memory is full ({} MB sparse, {} MB coherent used) – its buffers stay PC-only",
                u.sparse_used() >> 20,
                u.used() >> 20
            );
        }
        return None;
    };
    let mut g = HEAP_UMA.lock().unwrap();
    let Some(e) = g.as_mut().and_then(|m| m.get_mut(&heap)) else {
        drop(g);
        if u.is_sparse(p) {
            unsafe { super::super::sparse::free(p) };
        } else {
            u.free(p);
        }
        return None;
    };
    if let Some(existing) = e.block {
        let cr = e.cpu_readback;
        drop(g);
        if u.is_sparse(p) {
            unsafe { super::super::sparse::free(p) };
        } else {
            u.free(p);
        }
        return Some((existing, cr));
    }
    e.block = Some(p);
    drop(g);
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 4 {
        let kind = if u.is_sparse(p) { "sparse VRAM" } else { "coherent RAM" };
        crate::xlog_info!("D3D12.X: heap {heap:#x} ({size:#x} bytes) holds buffers: in {kind} at {p:#x}");
    }
    Some((p, cpu_readback))
}

/// ID3D12Heap::Release: its block of unified memory goes with it.
pub(super) unsafe extern "system" fn mem_heap_release(this: *mut c_void) -> u32 {
    release_taking_first(
        this,
        || {
            forget_tracked_heap(this as usize);
            HEAP_UMA.lock().unwrap().as_mut().and_then(|m| m.remove(&(this as usize))).and_then(|e| e.block)
        },
        |gone| {
            if let (Some(p), Some(u)) = (gone, crate::gpu::uma::get()) {
                if u.is_sparse(p) {
                    super::super::sparse::free(p);
                } else {
                    u.free(p);
                }
            }
        },
    )
}

#[cfg(test)]
mod release_order_tests;

use super::*;

#[cfg(feature = "t-d3d12x-sparse")]
mod deferred;
#[cfg(feature = "t-d3d12x-sparse")]
mod downloads;
#[cfg(feature = "t-d3d12x-sparse")]
mod gpu_writes;
#[cfg(feature = "t-d3d12x-sparse")]
mod level_pages;
#[cfg(feature = "t-d3d12x-sparse")]
mod page_sources;
#[cfg(feature = "t-d3d12x-sparse")]
mod placements;
#[cfg(feature = "t-d3d12x-sparse")]
mod stream_recheck;
#[cfg(feature = "t-d3d12x-sparse")]
mod title_bytes;
#[cfg(feature = "t-d3d12x-sparse")]
mod title_queue_uploads;
#[cfg(feature = "t-d3d12x-sparse")]
mod watch_ranges;
#[cfg(feature = "t-d3d12x-sparse")]
mod written_pages;

unsafe fn read_r8(dev: &ID3D12Device, queue: &ID3D12CommandQueue, texture: &ID3D12Resource) -> Vec<u8> {
    own_work(|| {
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0;
        dev.GetCopyableFootprints(&texture.GetDesc(), 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total));
        let mut readback = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() },
            D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback,
        ).unwrap();
        let readback: ID3D12Resource = readback.unwrap();
        let allocator: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        let barrier = |before, after| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(texture), Subresource: 0, StateBefore: before, StateAfter: after }) },
            ..Default::default()
        };
        list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&readback), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint } };
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(texture), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        crate::gpu::fence::wait(&fence, 1, dev, None, 5_000).unwrap();
        let mut data = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut data)).unwrap();
        let mut out = Vec::with_capacity(64 * 64);
        for y in 0..64 {
            out.extend_from_slice(std::slice::from_raw_parts((data as *const u8).add(footprint.Offset as usize + y * footprint.Footprint.RowPitch as usize), 64));
        }
        readback.Unmap(0, None);
        out
    })
}

/// The title queue's upload state for a test: none left by an earlier queue at the same address,
/// and none left behind.
struct DirectQueueUploads(usize);

impl DirectQueueUploads {
    fn new(queue: &ID3D12CommandQueue) -> Self {
        let key = queue.as_raw() as usize;
        let stale = ON_QUEUE.lock().unwrap().remove(&key);
        if let Some(s) = stale {
            let taken = s.lock().unwrap().take();
            drop(taken);
        }
        Self(key)
    }
}

impl Drop for DirectQueueUploads {
    fn drop(&mut self) {
        let state = ON_QUEUE.lock().unwrap().remove(&self.0);
        if let Some(s) = state {
            let taken = s.lock().unwrap().take();
            drop(taken);
        }
    }
}

struct SendSyncFence(ID3D12Fence);
unsafe impl Send for SendSyncFence {}
unsafe impl Sync for SendSyncFence {}

#[allow(dead_code)]
struct SendResource(ID3D12Resource);
unsafe impl Send for SendResource {}

/// Panic-safe fence gate guard: guarantees any test-gated command queue is unblocked on unwind.
struct GateGuard {
    gate: ID3D12Fence,
    value: u64,
    signaled: bool,
}

impl GateGuard {
    fn new(gate: ID3D12Fence, value: u64) -> Self {
        Self { gate, value, signaled: false }
    }

    fn signal_now(&mut self) {
        if !self.signaled {
            self.signaled = true;
            let _ = unsafe { self.gate.Signal(self.value) };
        }
    }
}

impl Drop for GateGuard {
    fn drop(&mut self) {
        self.signal_now();
    }
}

/// Records synchronous D3D12 destruction of a resource via `ID3DDestructionNotifier`, checking
/// that upload locks (`FREE`, `ON_QUEUE`, per-queue `slot`) are all unlocked and recording the
/// queue's completed upload fence value at the exact instant of COM destruction.
struct DestroyProbe {
    destroyed: std::sync::atomic::AtomicUsize,
    free_unlocked: AtomicBool,
    on_queue_unlocked: AtomicBool,
    slot_unlocked: AtomicBool,
    fence_at_destroy: AtomicU64,
    slot: Option<QueueUploadState>,
    fence: Option<SendSyncFence>,
}

impl DestroyProbe {
    unsafe fn attach(
        res: &ID3D12Resource,
        slot: Option<QueueUploadState>,
        fence: Option<ID3D12Fence>,
    ) -> Option<Arc<Self>> {
        use windows::Win32::Graphics::Direct3D::ID3DDestructionNotifier;
        let probe = Arc::new(Self {
            destroyed: std::sync::atomic::AtomicUsize::new(0),
            free_unlocked: AtomicBool::new(false),
            on_queue_unlocked: AtomicBool::new(false),
            slot_unlocked: AtomicBool::new(false),
            fence_at_destroy: AtomicU64::new(0),
            slot,
            fence: fence.map(SendSyncFence),
        });
        let Ok(notifier) = res.cast::<ID3DDestructionNotifier>() else { return None };
        let ctx = Arc::into_raw(Arc::clone(&probe)) as *const c_void;
        if notifier.RegisterDestructionCallback(Some(Self::on_destroy), ctx).is_err() {
            drop(Arc::from_raw(ctx as *const Self));
            return None;
        }
        // Drop `notifier` immediately so the probe adds zero COM refcount to `res`.
        drop(notifier);
        Some(probe)
    }

    unsafe extern "system" fn on_destroy(ctx: *mut c_void) {
        let p = Arc::from_raw(ctx as *const Self);
        p.free_unlocked.store(texture_upload::free_is_unlocked_for_test(), Ordering::SeqCst);
        p.on_queue_unlocked.store(ON_QUEUE.try_lock().is_ok(), Ordering::SeqCst);
        let slot_ok = p.slot.as_ref().map_or(true, |s| s.try_lock().is_ok());
        p.slot_unlocked.store(slot_ok, Ordering::SeqCst);
        if let Some(f) = &p.fence {
            p.fence_at_destroy.store(super::super::real::fence_completed(&f.0), Ordering::SeqCst);
        }
        p.destroyed.fetch_add(1, Ordering::SeqCst);
    }
}

thread_local! {
    /// the VirtualQuery calls `mirror_source` made on this thread
    pub(super) static QUERIES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// One call of the queue's page-mapping method: `ranges` (kind, start, count) from GPU-view
/// address `dest` on, in the pool of `pages` pages at `pool`.
unsafe fn map_pages(dest: usize, ranges: &[[u32; 3]], pool: usize, pages: u32) {
    // (a batch: the first destination, the number of ranges, a pointer to them)
    let batch = [dest as u64, ranges.len() as u64, ranges.as_ptr() as u64];
    assert!(crate::hle::kernelx::mirrors::apply_batches(1, batch.as_ptr() as usize, pool, pages).is_some());
}

/// A pair of views of `size` bytes (a size of the test's own: no other test's views pair with
/// these) and `n` physical pages of the title at their home, the pool: (CPU view, GPU view,
/// the pages, their home).
unsafe fn paged_views(size: usize, n: usize) -> (usize, usize, Vec<usize>, usize) {
    use crate::hle::kernelx::{self, mirrors};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_RESERVE, PAGE_READWRITE};
    let cpu = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) as usize;
    let gpu = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) as usize;
    assert!(cpu != 0 && gpu != 0);
    mirrors::reserved(cpu, size, 0x2040_2000, 0x04);
    assert!(mirrors::reserved(gpu, size, 0x2040_2000, 0x801));
    let (mut k, mut pages) = (n, vec![0usize; n]);
    assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut k, pages.as_mut_ptr()), 1);
    let home = kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), n, 0, 4, pages.as_mut_ptr()) as usize;
    assert_ne!(home, 0);
    (cpu, gpu, pages, home)
}

/// The pages and the views of `paged_views` go.
unsafe fn drop_paged_views(cpu: usize, gpu: usize, mut pages: Vec<usize>) {
    use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
    crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), pages.len(), pages.as_mut_ptr());
    crate::hle::kernelx::mirrors::released(cpu);
    VirtualFree(cpu as *mut c_void, 0, MEM_RELEASE);
    VirtualFree(gpu as *mut c_void, 0, MEM_RELEASE);
}
const ALL: u32 = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
static TEST_LOCK: Mutex<()> = Mutex::new(());

pub(in crate::hle::d3d12x) fn console_desc(dim: u32, w: u64, h: u32, array_or_depth: u16, mips: u16, format: u32, layout: u32) -> [u8; 0x38] {
    let mut d = [0u8; 0x38];
    d[0..4].copy_from_slice(&dim.to_le_bytes());
    d[0x10..0x18].copy_from_slice(&w.to_le_bytes());
    d[0x18..0x1C].copy_from_slice(&h.to_le_bytes());
    d[0x1C..0x1E].copy_from_slice(&array_or_depth.to_le_bytes());
    d[0x1E..0x20].copy_from_slice(&mips.to_le_bytes());
    d[0x20..0x24].copy_from_slice(&format.to_le_bytes());
    d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    d[0x2C..0x30].copy_from_slice(&layout.to_le_bytes());
    d
}

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

use super::*;

const POOL_TILES: u32 = 64;
const DEFAULT_WAIT_LIMIT_MS: u32 = 5000;

struct FakeGpu {
    dev: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    fence_val: u64,
    wait_limit_ms: u32,
    event: HANDLE,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    upload: ID3D12Resource,
    upload_ptr: *mut u8,
    readback: ID3D12Resource,
    readback_ptr: *mut u8,
    /// `(res_gpu_va, byte_len, reserved_resource)` for each GPU-view window managed by the fake.
    windows: Vec<(u64, u64, ID3D12Resource)>,
    /// `(heap, placed_buffer_over_heap)` pairs allocated on demand (`POOL_TILES` tiles each).
    heaps: Vec<(ID3D12Heap, ID3D12Resource)>,
    free_tiles: Vec<(usize, u32)>,
    offset_tile: HashMap<i64, (usize, u32)>,
}

unsafe impl Send for FakeGpu {}

impl Drop for FakeGpu {
    fn drop(&mut self) {
        if !self.event.is_invalid() {
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }
}

/// Whether every page of `[from, from + len)` is committed and readable.
unsafe fn readable(from: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS};
    let mut at = from;
    while at < from + len {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(at as *const c_void, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0
            || m.State != MEM_COMMIT
            || m.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0
        {
            return false;
        }
        at = m.BaseAddress as usize + m.RegionSize;
    }
    true
}

/// `ReadProcessMemory` of `len` bytes of this process from `from` to `to`, tried again while the
/// source stays readable: with many tests at once the kernel's copy fails now and then (299 after
/// a whole chunk of pages) though both ends stay committed, and the same read works right after.
/// The error and how far the last try got when it does not.
unsafe fn read_own(from: usize, to: *mut u8, len: usize) -> Result<(), (u32, usize)> {
    let mut last = (0, 0);
    for attempt in 0..8 {
        let mut done = 0usize;
        if ReadProcessMemory(GetCurrentProcess(), from as *const c_void, to.cast(), len, &mut done) != 0 && done == len {
            return Ok(());
        }
        last = (windows_sys::Win32::Foundation::GetLastError(), done);
        if !readable(from, len) {
            break;
        }
        if attempt == 0 {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    Err(last)
}

/// What a failed read of `len` bytes from `from` to `to` met: the error, how far it got, the state of
/// the pages at both ends, and whether the same read into other memory works now.
unsafe fn read_failure(error: u32, done: usize, from: usize, to: usize, len: usize) -> String {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION};
    let pages = |at: usize| {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(at as *const c_void, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
            return format!("{at:#x} not known");
        }
        format!("{at:#x} state {:#x} protect {:#x} in {:#x}+{:#x} of {:#x}", m.State, m.Protect, m.BaseAddress as usize, m.RegionSize, m.AllocationBase as usize)
    };
    let (mut other, mut again) = (vec![0u8; len], 0usize);
    let ok = ReadProcessMemory(GetCurrentProcess(), from as *const c_void, other.as_mut_ptr().cast(), len, &mut again);
    format!("error {error} after {done:#x}; from {}, {}; to {}, {}; again into other memory: {ok}, {again:#x}",
        pages(from), pages(from + done.min(len - 1)), pages(to), pages(to + done.min(len - 1)))
}

impl FakeGpu {
    unsafe fn new(dev: ID3D12Device, windows: Vec<(u64, u64, ID3D12Resource)>) -> Self {
        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("FakeGpu queue");
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("FakeGpu fence");
        let event = CreateEventW(None, false, false, None).expect("FakeGpu event");
        let alloc: ID3D12CommandAllocator = dev
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("FakeGpu allocator");
        let list: ID3D12GraphicsCommandList = dev
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
            .expect("FakeGpu list");
        list.Close().expect("FakeGpu initial close");

        let up_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: VIEW_TILE as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut upload: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &up_desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut upload,
        )
        .expect("FakeGpu upload buffer");
        let upload = upload.expect("FakeGpu upload buffer");
        let mut ptr: *mut c_void = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut ptr)).expect("FakeGpu upload map");

        let mut readback: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &up_desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut readback,
        )
        .expect("FakeGpu readback buffer");
        let readback = readback.expect("FakeGpu readback buffer");
        let mut rb_ptr: *mut c_void = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut rb_ptr)).expect("FakeGpu readback map");

        Self {
            dev,
            queue,
            fence,
            fence_val: 0,
            wait_limit_ms: DEFAULT_WAIT_LIMIT_MS,
            event,
            alloc,
            list,
            upload,
            upload_ptr: ptr as *mut u8,
            readback,
            readback_ptr: rb_ptr as *mut u8,
            windows,
            heaps: Vec::new(),
            free_tiles: Vec::new(),
            offset_tile: HashMap::new(),
        }
    }

    unsafe fn wait_idle(&mut self, context_at: Option<u64>) {
        self.fence_val += 1;
        let target = self.fence_val;
        super::super::real::native_queue_signal(&self.queue, &self.fence, target).expect("FakeGpu signal");
        if super::super::real::fence_completed(&self.fence) >= target {
            return;
        }
        let limit_ms = self.wait_limit_ms.max(1);
        let t0 = Instant::now();
        loop {
            self.fence.SetEventOnCompletion(target, self.event).expect("FakeGpu SetEventOnCompletion");
            let elapsed = t0.elapsed().as_millis() as u64;
            let left = (limit_ms as u64).saturating_sub(elapsed).max(1) as u32;
            WaitForSingleObject(self.event, left);
            let done = super::super::real::fence_completed(&self.fence);
            if done >= target {
                return;
            }
            if t0.elapsed() >= Duration::from_millis(limit_ms as u64) {
                panic!(
                    "FakeGpu: wait_idle timed out after {} ms (at={:#x}, target={}, completed={}): \
                         the fake's queue is held; on Intel it waits for every older mapping of the device",
                    limit_ms,
                    context_at.unwrap_or(0),
                    target,
                    done
                );
            }
        }
    }

    unsafe fn hold_queue(&mut self, fence: &ID3D12Fence, value: u64) {
        // Bypass `deferred_queue` so the fake's unadopted queue blocks directly on the GPU and
        // never enters `deferred_queue::STATE.queues` (preventing post-unwind flush after drop).
        let _defer_off = super::super::deferred_queue::test_hooks::ThreadEnableGuard::disable();
        super::super::real::native_queue_wait(&self.queue, fence, value).expect("FakeGpu hold_queue Wait");
    }

    unsafe fn alloc_tile(&mut self) -> (usize, u32) {
        if let Some(t) = self.free_tiles.pop() {
            return t;
        }
        let heap_bytes = (POOL_TILES as u64) * (VIEW_TILE as u64);
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: heap_bytes,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        self.dev.CreateHeap(&heap_desc, &mut heap).expect("FakeGpu pool heap");
        let heap = heap.expect("FakeGpu pool heap");

        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: heap_bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut placed: Option<ID3D12Resource> = None;
        self.dev
            .CreatePlacedResource(&heap, 0, &buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut placed)
            .expect("FakeGpu placed buffer");
        let placed = placed.expect("FakeGpu placed buffer");

        let hi = self.heaps.len();
        self.heaps.push((heap, placed));
        for ti in (0..POOL_TILES).rev() {
            self.free_tiles.push((hi, ti));
        }
        self.free_tiles.pop().unwrap()
    }

    unsafe fn upload_cpu_to_tile(
        &mut self,
        cpu: usize,
        tile: (usize, u32),
        off: usize,
        len: usize,
        allow_holes: bool,
        context_at: Option<u64>,
    ) {
        assert!(off + len <= VIEW_TILE, "FakeGpu upload range out of tile bounds");
        if len == 0 {
            return;
        }
        if let Err((error, done)) = read_own(cpu + off, self.upload_ptr, len) {
            if !allow_holes {
                panic!("FakeGpu could not read CPU page {cpu:#x} (+{off:#x}, {len:#x}): {}", read_failure(error, done, cpu + off, self.upload_ptr as usize, len));
            }
            // Copy per 4 KiB page, zeroing uncommitted holes during sync of partially decommitted
            // pages; a page that is there and still cannot be read is a failure, not a hole.
            let mut pos = 0usize;
            while pos < len {
                let step = (4096 - ((off + pos) & 4095)).min(len - pos);
                let at = cpu + off + pos;
                if let Err((error, done)) = read_own(at, self.upload_ptr.add(pos), step) {
                    if readable(at, step) {
                        panic!("FakeGpu could not read CPU page {at:#x} ({step:#x}): {}", read_failure(error, done, at, self.upload_ptr.add(pos) as usize, step));
                    }
                    std::ptr::write_bytes(self.upload_ptr.add(pos), 0, step);
                }
                pos += step;
            }
        }
        self.alloc.Reset().expect("FakeGpu alloc reset");
        self.list.Reset(&self.alloc, None).expect("FakeGpu list reset");
        let dst = &self.heaps[tile.0].1;
        self.list.CopyBufferRegion(
            dst,
            (tile.1 as u64) * (VIEW_TILE as u64) + off as u64,
            &self.upload,
            0,
            len as u64,
        );
        self.list.Close().expect("FakeGpu list close");
        let cmd: ID3D12CommandList = self.list.cast().unwrap();
        super::super::real::native_queue_execute(&self.queue, &cmd);
        self.wait_idle(context_at);
    }

    unsafe fn readback_tile_to_cpu(&mut self, tile: (usize, u32), cpu: usize, off: usize, len: usize) {
        assert!(off + len <= VIEW_TILE, "FakeGpu readback range out of tile bounds");
        if len == 0 {
            return;
        }
        self.alloc.Reset().expect("FakeGpu alloc reset");
        self.list.Reset(&self.alloc, None).expect("FakeGpu list reset");
        let src = &self.heaps[tile.0].1;
        self.list.CopyBufferRegion(
            &self.readback,
            0,
            src,
            (tile.1 as u64) * (VIEW_TILE as u64) + off as u64,
            len as u64,
        );
        self.list.Close().expect("FakeGpu list close");
        let cmd: ID3D12CommandList = self.list.cast().unwrap();
        super::super::real::native_queue_execute(&self.queue, &cmd);
        self.wait_idle(None);
        std::ptr::copy_nonoverlapping(self.readback_ptr, (cpu + off) as *mut u8, len);
    }

    unsafe fn map_tile(&mut self, cpu: usize, at: u64, offset: i64) {
        let tile = if let Some(&existing) = self.offset_tile.get(&offset) {
            existing
        } else {
            let fresh = self.alloc_tile();
            self.offset_tile.insert(offset, fresh);
            self.upload_cpu_to_tile(cpu, fresh, 0, VIEW_TILE, false, Some(at));
            fresh
        };
        let Some((win_va, _, res)) = self
            .windows
            .iter()
            .find(|&&(va, len, _)| at >= va && at + (VIEW_TILE as u64) <= va + len)
            .cloned()
        else {
            panic!("FakeGpu: MAP address {at:#x} is outside registered reserved windows");
        };
        assert_eq!((at - win_va) % (VIEW_TILE as u64), 0, "FakeGpu: unaligned tile address {at:#x}");
        let tile_x = ((at - win_va) / (VIEW_TILE as u64)) as u32;
        let heap = self.heaps[tile.0].0.clone();
        let heap_offset = tile.1;
        let coord = D3D12_TILED_RESOURCE_COORDINATE { X: tile_x, ..Default::default() };
        let region = D3D12_TILE_REGION_SIZE { NumTiles: 1, UseBox: false.into(), ..Default::default() };
        let flag = D3D12_TILE_RANGE_FLAG_NONE;
        let count = 1u32;
        let queue = self.queue.clone();
        super::super::real::send_tile_mapping(&queue, || {
            queue.UpdateTileMappings(
                &res,
                1,
                Some(&coord),
                Some(&region),
                Some(&heap),
                1,
                Some(&flag),
                Some(&heap_offset),
                Some(&count),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        });
        self.wait_idle(Some(at));
    }

    fn free_offset_tile(&mut self, offset: i64) {
        if let Some(tile) = self.offset_tile.remove(&offset) {
            self.free_tiles.push(tile);
        }
    }
}

struct FenceMark {
    fence: ID3D12Fence,
    value: u64,
}

unsafe impl Send for FenceMark {}

impl FenceMark {
    fn reached(&self) -> bool {
        if self.value == u64::MAX {
            return false;
        }
        let done = unsafe { super::super::real::fence_completed(&self.fence) };
        done != u64::MAX && done >= self.value
    }
}

struct PendingMapMark {
    mark: FenceMark,
    unmap: bool,
}

struct FakeInner {
    next_offset: i64,
    /// Live CPU page -> current Wine-like offset (detached on `decommit_cpu`).
    cpu_to_offset: HashMap<usize, i64>,
    /// Offset -> originating CPU page (used by default `read`).
    offset_cpu: HashMap<i64, usize>,
    /// Active view reference counts per offset (not a set: mirrors Wine's counter).
    offset_counts: HashMap<i64, usize>,
    /// Offsets whose CPU page was decommitted while `offset_counts[offset] > 0`.
    orphaned_offsets: HashSet<i64>,
    /// Currently mapped GPU tile address `at` -> offset.
    mapped_at: HashMap<u64, i64>,
    /// Views made and not dropped: id -> (offset, `at`). An id is never given twice.
    ids: HashMap<u64, (i64, u64)>,
    last_id: u64,
    /// Queued tile mappings/unmaps awaiting GPU completion at `at`.
    pending_unmaps: HashMap<u64, Vec<PendingMapMark>>,
    /// Per-retired-view fence groups for each offset (`one inner Vec = one retired view`).
    drop_fences: HashMap<i64, Vec<Vec<FenceMark>>>,
    /// Optional `read(at)` overrides (`Some(None)` => return `false`, `Some(Some(bytes))` => return bytes).
    read_overrides: HashMap<u64, Option<Vec<u8>>>,
    /// Optional `query()` override (e.g. simulate unsupported ABI version or error).
    query_override: Option<Result<ViewInfo, i32>>,
    /// Refusal and failure controls for tests.
    refuse_all_maps: bool,
    refuse_next_maps: usize,
    refuse_cpus: HashSet<usize>,
    fail_next_drops: usize,
    fail_drop_status: i32,
    force_refuse_next_drops: usize,
    /// Recorded MAP and DROP requests with their outcomes (`take_maps` / `take_drops`).
    maps: Vec<(MapReq, i64)>,
    drops: Vec<(DropReq, bool)>,
    /// Accounting (`made`/`dropped` in 16 KiB host pages per view; `held_bytes`/`orphaned_bytes`
    /// in bytes counting each unique page once; plus call counts).
    made_host_pages: u64,
    dropped_host_pages: u64,
    map_calls: usize,
    drop_calls: usize,
    query_calls: usize,
    read_calls: usize,
    map_requests_total: usize,
    drop_requests_total: usize,
    /// Optional GPU tile backing for tests using real reserved buffers.
    gpu: Option<FakeGpu>,
}

impl FakeInner {
    fn new(gpu: Option<FakeGpu>) -> Self {
        Self {
            next_offset: VIEW_TILE as i64,
            cpu_to_offset: HashMap::new(),
            offset_cpu: HashMap::new(),
            offset_counts: HashMap::new(),
            orphaned_offsets: HashSet::new(),
            mapped_at: HashMap::new(),
            ids: HashMap::new(),
            last_id: 0,
            pending_unmaps: HashMap::new(),
            drop_fences: HashMap::new(),
            read_overrides: HashMap::new(),
            query_override: None,
            refuse_all_maps: false,
            refuse_next_maps: 0,
            refuse_cpus: HashSet::new(),
            fail_next_drops: 0,
            fail_drop_status: 0,
            force_refuse_next_drops: 0,
            maps: Vec::new(),
            drops: Vec::new(),
            made_host_pages: 0,
            dropped_host_pages: 0,
            map_calls: 0,
            drop_calls: 0,
            query_calls: 0,
            read_calls: 0,
            map_requests_total: 0,
            drop_requests_total: 0,
            gpu,
        }
    }

    fn settle_unmaps_at(&mut self, at: u64) -> bool {
        let Some(marks) = self.pending_unmaps.get_mut(&at) else {
            return true;
        };
        let mut unmap_finished = false;
        marks.retain(|m| {
            if m.mark.reached() {
                if m.unmap {
                    unmap_finished = true;
                }
                false
            } else {
                true
            }
        });
        if unmap_finished {
            self.mapped_at.remove(&at);
        }
        let settled = marks.is_empty();
        if settled {
            self.pending_unmaps.remove(&at);
        }
        settled
    }

    fn view_info(&self) -> ViewInfo {
        ViewInfo {
            version: ABI_VERSION,
            made: self.made_host_pages,
            dropped: self.dropped_host_pages,
            held_bytes: (self.offset_counts.len() * VIEW_TILE) as u64,
            orphaned_bytes: (self.orphaned_offsets.len() * VIEW_TILE) as u64,
            lost: 0,
        }
    }
}

/// Cloneable control handle for tests to inspect call counts, inject refusals, set `read`
/// results, and register unmap/drop fences while `FakeViewMaker` is owned by `State`.
#[derive(Clone)]
pub(in crate::hle::d3d12x) struct FakeViewControl(Arc<Mutex<FakeInner>>);

/// Test `ViewMaker` implementing Wine's view refcounting, guard-address checks, fence/unmap
/// assertions, customizable `read()`, and optional GPU tile mapping via `real::send_tile_mapping`.
pub(in crate::hle::d3d12x) struct FakeViewMaker(Arc<Mutex<FakeInner>>);

impl FakeViewMaker {
    /// Headless fake (verifies refcounting, guards, fences, and `read` without GPU tile mapping).
    pub(in crate::hle::d3d12x) fn new() -> (Self, FakeViewControl) {
        let inner = Arc::new(Mutex::new(FakeInner::new(None)));
        (Self(Arc::clone(&inner)), FakeViewControl(inner))
    }

    /// GPU-backed fake: maps tiles of its own `DEFAULT` heap onto `windows` through its own
    /// queue via `real::send_tile_mapping`. Because tiles live in a separate `DEFAULT` heap
    /// rather than shared direct memory, initial bytes are uploaded only when an offset gets a
    /// fresh tile; call `FakeViewControl::cpu_to_gpu` / `gpu_to_cpu` (or `cpu_wrote` /
    /// `gpu_wrote`) after CPU or GPU writes to mirror shared-memory visibility. Note that on
    /// Intel adapters `send_tile_mapping` serializes every mapping behind older mappings of
    /// the device.
    pub(in crate::hle::d3d12x) unsafe fn with_gpu(
        dev: ID3D12Device,
        windows: Vec<(u64, u64, ID3D12Resource)>,
    ) -> (Self, FakeViewControl) {
        let gpu = FakeGpu::new(dev, windows);
        let inner = Arc::new(Mutex::new(FakeInner::new(Some(gpu))));
        (Self(Arc::clone(&inner)), FakeViewControl(inner))
    }
}

impl FakeViewControl {
    pub(in crate::hle::d3d12x) fn info(&self) -> ViewInfo {
        self.0.lock().unwrap().view_info()
    }

    pub(in crate::hle::d3d12x) fn map_calls(&self) -> usize {
        self.0.lock().unwrap().map_calls
    }

    pub(in crate::hle::d3d12x) fn drop_calls(&self) -> usize {
        self.0.lock().unwrap().drop_calls
    }

    pub(in crate::hle::d3d12x) fn map_requests_total(&self) -> usize {
        self.0.lock().unwrap().map_requests_total
    }

    pub(in crate::hle::d3d12x) fn drop_requests_total(&self) -> usize {
        self.0.lock().unwrap().drop_requests_total
    }

    pub(in crate::hle::d3d12x) fn take_maps(&self) -> Vec<(MapReq, i64)> {
        std::mem::take(&mut self.0.lock().unwrap().maps)
    }

    pub(in crate::hle::d3d12x) fn take_drops(&self) -> Vec<(DropReq, bool)> {
        std::mem::take(&mut self.0.lock().unwrap().drops)
    }

    pub(in crate::hle::d3d12x) fn count_of(&self, offset: i64) -> usize {
        self.0.lock().unwrap().offset_counts.get(&offset).copied().unwrap_or(0)
    }

    pub(in crate::hle::d3d12x) fn set_refuse_all_maps(&self, refuse: bool) {
        self.0.lock().unwrap().refuse_all_maps = refuse;
    }

    pub(in crate::hle::d3d12x) fn set_refuse_next_maps(&self, n: usize) {
        self.0.lock().unwrap().refuse_next_maps = n;
    }

    pub(in crate::hle::d3d12x) fn set_fail_next_drops(&self, n: usize, status: i32) {
        let mut g = self.0.lock().unwrap();
        g.fail_next_drops = n;
        g.fail_drop_status = status;
    }

    pub(in crate::hle::d3d12x) fn set_force_refuse_next_drops(&self, n: usize) {
        self.0.lock().unwrap().force_refuse_next_drops = n;
    }

    pub(in crate::hle::d3d12x) fn refuse_cpu(&self, cpu: usize, refuse: bool) {
        let mut g = self.0.lock().unwrap();
        if refuse {
            g.refuse_cpus.insert(cpu);
        } else {
            g.refuse_cpus.remove(&cpu);
        }
    }

    pub(in crate::hle::d3d12x) fn set_query_override(&self, ov: Option<Result<ViewInfo, i32>>) {
        self.0.lock().unwrap().query_override = ov;
    }

    pub(in crate::hle::d3d12x) fn set_read_override(&self, at: u64, bytes: Option<Vec<u8>>) {
        self.0.lock().unwrap().read_overrides.insert(at, bytes);
    }

    pub(in crate::hle::d3d12x) fn clear_read_override(&self, at: u64) {
        self.0.lock().unwrap().read_overrides.remove(&at);
    }

    /// Override the GPU wait timeout in milliseconds (default 5000 ms).
    pub(in crate::hle::d3d12x) fn set_wait_limit_ms(&self, ms: u32) {
        if let Some(gpu) = self.0.lock().unwrap().gpu.as_mut() {
            gpu.wait_limit_ms = ms;
        }
    }

    /// Queue `Wait(fence, value)` on the fake's own command queue (for wait-timeout tests).
    pub(in crate::hle::d3d12x) unsafe fn hold_queue(&self, fence: &ID3D12Fence, value: u64) {
        if let Some(gpu) = self.0.lock().unwrap().gpu.as_mut() {
            gpu.hold_queue(fence, value);
        }
    }

    /// Upload the CPU page of every live (non-orphaned) GPU-backed offset into its backing
    /// tile, including offsets currently held only in `gone`. Caller must wait for any prior
    /// GPU work reading/writing these tiles first.
    pub(in crate::hle::d3d12x) unsafe fn cpu_to_gpu(&self) {
        let mut g = self.0.lock().unwrap();
        let inner = &mut *g;
        let Some(gpu) = inner.gpu.as_mut() else { return };
        let targets: Vec<(usize, (usize, u32))> = gpu
            .offset_tile
            .iter()
            .filter(|(off, _)| !inner.orphaned_offsets.contains(*off))
            .filter_map(|(off, &tile)| inner.offset_cpu.get(off).copied().map(|cpu| (cpu, tile)))
            .collect();
        for (cpu, tile) in targets {
            gpu.upload_cpu_to_tile(cpu, tile, 0, VIEW_TILE, true, None);
        }
    }

    /// Read back every live (non-orphaned) GPU-backed offset's tile into its CPU page.
    /// Caller must wait for GPU work writing these tiles first, and call this before any CPU
    /// write and before the last DROP frees the tile. Note: writes by the CPU wake write-watch.
    pub(in crate::hle::d3d12x) unsafe fn gpu_to_cpu(&self) {
        let mut g = self.0.lock().unwrap();
        let inner = &mut *g;
        let Some(gpu) = inner.gpu.as_mut() else { return };
        let targets: Vec<((usize, u32), usize)> = gpu
            .offset_tile
            .iter()
            .filter(|(off, _)| !inner.orphaned_offsets.contains(*off))
            .filter_map(|(off, &tile)| {
                let cpu = *inner.offset_cpu.get(off)?;
                (inner.cpu_to_offset.get(&cpu) == Some(off)).then_some((tile, cpu))
            })
            .collect();
        for (tile, cpu) in targets {
            gpu.readback_tile_to_cpu(tile, cpu, 0, VIEW_TILE);
        }
    }

    /// Targeted sync for `[off, off + len)` written on the CPU to `cpu`'s live (non-orphaned) tile.
    pub(in crate::hle::d3d12x) unsafe fn cpu_wrote(&self, cpu: usize, off: usize, len: usize) {
        let mut g = self.0.lock().unwrap();
        let inner = &mut *g;
        let Some(offset) = inner.cpu_to_offset.get(&cpu).copied() else { return };
        if inner.orphaned_offsets.contains(&offset) {
            return;
        }
        let Some(gpu) = inner.gpu.as_mut() else { return };
        let Some(&tile) = gpu.offset_tile.get(&offset) else { return };
        gpu.upload_cpu_to_tile(cpu, tile, off, len, false, None);
    }

    /// Targeted readback for `[off, off + len)` written on the GPU into `offset`'s live tile.
    pub(in crate::hle::d3d12x) unsafe fn gpu_wrote(&self, offset: i64, off: usize, len: usize) {
        let mut g = self.0.lock().unwrap();
        let inner = &mut *g;
        if inner.orphaned_offsets.contains(&offset) {
            return;
        }
        let Some(&cpu) = inner.offset_cpu.get(&offset) else { return };
        if inner.cpu_to_offset.get(&cpu) != Some(&offset) {
            return;
        }
        let Some(gpu) = inner.gpu.as_mut() else { return };
        let Some(&tile) = gpu.offset_tile.get(&offset) else { return };
        gpu.readback_tile_to_cpu(tile, cpu, off, len);
    }

    /// Notify the fake that GPU tile `at` has finished unmapping (fake unit tests only).
    pub(in crate::hle::d3d12x) fn note_unmapped(&self, at: u64) {
        let mut g = self.0.lock().unwrap();
        g.mapped_at.remove(&at);
        g.pending_unmaps.remove(&at);
    }

    /// Register an in-flight unmap on `at` behind `(fence, value)`: any `MAP` at `at` before
    /// `fence >= value` panics; once reached, `at` is automatically treated as unmapped
    /// (fake unit tests only; `State` tests feed unmaps via `ViewMaker::mapping_queued`).
    pub(in crate::hle::d3d12x) fn note_unmap_queued(&self, at: u64, fence: ID3D12Fence, value: u64) {
        self.0
            .lock()
            .unwrap()
            .pending_unmaps
            .entry(at)
            .or_default()
            .push(PendingMapMark { mark: FenceMark { fence, value }, unmap: true });
    }

    /// Register one retired view's complete fence group on `offset`. Separate calls create
    /// separate retired-view groups so an older record on the same offset can drop once its
    /// own fences complete while a younger record still waits. If the view's unmap is still in
    /// flight on the GPU, call `note_unmap_queued` as well so it is not double-counted as live.
    pub(in crate::hle::d3d12x) fn note_drop_fences(&self, offset: i64, fences: Vec<(ID3D12Fence, u64)>) {
        let group: Vec<FenceMark> = fences.into_iter().map(|(fence, value)| FenceMark { fence, value }).collect();
        if group.is_empty() {
            return;
        }
        self.0.lock().unwrap().drop_fences.entry(offset).or_default().push(group);
    }

    /// Convenience wrapper registering a single-fence group for one retired view on `offset`.
    pub(in crate::hle::d3d12x) fn note_drop_fence(&self, offset: i64, fence: ID3D12Fence, value: u64) {
        self.note_drop_fences(offset, vec![(fence, value)]);
    }

    /// Simulate CPU decommit of page `cpu`: detaches `cpu` from its current offset and marks
    /// that offset orphaned if views still hold it, so a later commit+MAP gets a fresh offset.
    pub(in crate::hle::d3d12x) fn decommit_cpu(&self, cpu: usize) {
        let mut g = self.0.lock().unwrap();
        if let Some(off) = g.cpu_to_offset.remove(&cpu) {
            if g.offset_counts.get(&off).copied().unwrap_or(0) > 0 {
                g.orphaned_offsets.insert(off);
            }
        }
    }
}

impl ViewMaker for FakeViewMaker {
    fn query(&self) -> Result<ViewInfo, i32> {
        let mut g = self.0.lock().unwrap();
        g.query_calls += 1;
        if let Some(ov) = g.query_override {
            return ov;
        }
        Ok(g.view_info())
    }

    fn map(&mut self, reqs: &[MapReq], out_views: &mut Vec<ViewRef>) -> Result<(), i32> {
        out_views.clear();
        if reqs.is_empty() {
            return Ok(());
        }
        let mut g = self.0.lock().unwrap();
        g.map_calls += 1;
        g.map_requests_total += reqs.len();
        out_views.reserve(reqs.len());

        for r in reqs {
            assert_eq!(r.bytes, VIEW_TILE, "FakeViewMaker expects 64 KiB tiles, got {}", r.bytes);
            assert!(
                g.settle_unmaps_at(r.at),
                "FakeViewMaker: MAP at {:#x} while an older queued unmap has not finished",
                r.at
            );
            assert!(
                !g.mapped_at.contains_key(&r.at),
                "FakeViewMaker: MAP at {:#x} while tile is still mapped (missing unmap)",
                r.at
            );
            if g.refuse_all_maps || g.refuse_cpus.contains(&r.cpu) {
                out_views.push(ViewRef::REFUSED);
                continue;
            }
            if g.refuse_next_maps > 0 {
                g.refuse_next_maps -= 1;
                out_views.push(ViewRef::REFUSED);
                continue;
            }
            let existing = g.cpu_to_offset.get(&r.cpu).copied();
            if let Some(off) = existing {
                if g.offset_counts.get(&off).copied().unwrap_or(0) >= MAX_VIEWS_PER_PAGE {
                    out_views.push(ViewRef::REFUSED);
                    continue;
                }
            }
            let offset = match existing {
                Some(off) => off,
                None => {
                    let off = g.next_offset;
                    g.next_offset += VIEW_TILE as i64;
                    g.cpu_to_offset.insert(r.cpu, off);
                    g.offset_cpu.insert(off, r.cpu);
                    off
                }
            };
            if let Some(gpu) = g.gpu.as_mut() {
                unsafe {
                    gpu.map_tile(r.cpu, r.at, offset);
                }
            }
            *g.offset_counts.entry(offset).or_default() += 1;
            g.mapped_at.insert(r.at, offset);
            g.last_id += 1;
            let id = g.last_id;
            g.ids.insert(id, (offset, r.at));
            g.made_host_pages += (r.bytes / HOST_PAGE) as u64;
            out_views.push(ViewRef { offset, id });
        }
        g.maps.extend(reqs.iter().copied().zip(out_views.iter().map(|v| v.offset)));
        Ok(())
    }

    fn drop_views(&mut self, reqs: &[DropReq], out_refused: &mut Vec<bool>) -> Result<usize, i32> {
        out_refused.clear();
        if reqs.is_empty() {
            return Ok(0);
        }
        let mut g = self.0.lock().unwrap();
        g.drop_calls += 1;
        if g.fail_next_drops > 0 {
            g.fail_next_drops -= 1;
            return Err(g.fail_drop_status);
        }
        g.drop_requests_total += reqs.len();
        out_refused.reserve(reqs.len());
        let mut refused = 0usize;

        for r in reqs {
            assert_eq!(r.bytes, VIEW_TILE, "FakeViewMaker expects 64 KiB tiles, got {}", r.bytes);
            if g.force_refuse_next_drops > 0 {
                g.force_refuse_next_drops -= 1;
                out_refused.push(true);
                refused += 1;
                continue;
            }

            // As Wine: an id that is unknown or used up, another address than the view's, and a
            // tile that still shows the page with no other view for it there are refused, and a
            // refused DROP never consumes fence groups.
            let offset = r.view.offset;
            let known = g.ids.get(&r.view.id).copied();
            let covered = g.ids.iter().any(|(&id, &made)| id != r.view.id && made == (offset, r.guard_at));
            let settled = g.settle_unmaps_at(r.guard_at);
            assert!(
                settled || known != Some((offset, r.guard_at)),
                "FakeViewMaker: DROP at {:#x} before a queued mapping there has finished",
                r.guard_at
            );
            let shown = g.mapped_at.get(&r.guard_at) == Some(&offset);
            if known != Some((offset, r.guard_at)) || (shown && !covered) {
                out_refused.push(true);
                refused += 1;
                continue;
            }

            let Some(&cur_cnt) = g.offset_counts.get(&offset) else {
                out_refused.push(true);
                refused += 1;
                continue;
            };

            // Settle finished unmaps for all addresses currently mapped to `offset`, then
            // verify the remaining count covers every still-live address and every unreached
            // retired-view fence group (or pending unmap).
            let ats: Vec<u64> = g
                .mapped_at
                .iter()
                .filter(|&(_, &o)| o == offset)
                .map(|(&at, _)| at)
                .collect();
            let mut live = 0usize;
            let mut unmapping = 0usize;
            for at in ats {
                let _ = g.settle_unmaps_at(at);
                if g.mapped_at.get(&at) == Some(&offset) {
                    if g.pending_unmaps
                        .get(&at)
                        .is_some_and(|ms| ms.iter().any(|m| m.unmap))
                    {
                        unmapping += 1;
                    } else {
                        live += 1;
                    }
                }
            }
            let mut first_unreached: Option<u64> = None;
            let open = if let Some(groups) = g.drop_fences.get_mut(&offset) {
                groups.retain(|grp| grp.iter().any(|m| !m.reached()));
                if let Some(m) = groups.iter().flat_map(|grp| grp.iter()).find(|m| !m.reached()) {
                    first_unreached = Some(m.value);
                }
                let len = groups.len();
                if len == 0 {
                    g.drop_fences.remove(&offset);
                }
                len
            } else {
                0
            };
            let rem = cur_cnt - 1;
            let needed = live + open.max(unmapping);
            if rem < needed {
                if let Some(val) = first_unreached {
                    panic!(
                        "FakeViewMaker: DROP of offset {:#x} before fence reached {} (rem={rem}, live={live}, open={open}, unmapping={unmapping})",
                        offset, val
                    );
                }
                let shown = live + unmapping;
                panic!(
                    "FakeViewMaker: DROP of offset {:#x} leaves {rem} views, but it is still mapped at {shown} addresses",
                    offset
                );
            }

            g.ids.remove(&r.view.id);
            *g.offset_counts.get_mut(&offset).unwrap() = rem;
            g.dropped_host_pages += (r.bytes / HOST_PAGE) as u64;
            if rem == 0 {
                g.offset_counts.remove(&offset);
                g.orphaned_offsets.remove(&offset);
                if let Some(cpu) = g.offset_cpu.remove(&offset) {
                    if g.cpu_to_offset.get(&cpu) == Some(&offset) {
                        g.cpu_to_offset.remove(&cpu);
                    }
                }
                if let Some(gpu) = g.gpu.as_mut() {
                    gpu.free_offset_tile(offset);
                }
            }
            out_refused.push(false);
        }
        g.drops.extend(reqs.iter().copied().zip(out_refused.iter().copied()));
        Ok(refused)
    }

    fn mapping_queued(&mut self, at: u64, unmap: bool, fence: &ID3D12Fence, value: u64) {
        let mut g = self.0.lock().unwrap();
        if !unmap {
            let _ = g.settle_unmaps_at(at);
            if g.mapped_at.contains_key(&at) {
                let has_queued_unmap = g
                    .pending_unmaps
                    .get(&at)
                    .is_some_and(|ms| ms.iter().any(|m| m.unmap));
                assert!(
                    has_queued_unmap,
                    "FakeViewMaker: pool tile mapped at {at:#x} over a live view without a prior unmap"
                );
            }
        }
        g.pending_unmaps.entry(at).or_default().push(PendingMapMark {
            mark: FenceMark { fence: fence.clone(), value },
            unmap,
        });
    }

    fn read(&self, at: u64, out: &mut [u8]) -> bool {
        let mut g = self.0.lock().unwrap();
        g.read_calls += 1;
        if let Some(ov) = g.read_overrides.get(&at) {
            return match ov {
                None => false,
                Some(bytes) if bytes.len() >= out.len() => {
                    out.copy_from_slice(&bytes[..out.len()]);
                    true
                }
                Some(_) => false,
            };
        }
        let Some(&offset) = g.mapped_at.get(&at) else {
            return false;
        };
        let Some(&cpu) = g.offset_cpu.get(&offset) else {
            return false;
        };
        if out.is_empty() {
            return true;
        }
        let mut done = 0usize;
        unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                cpu as *const c_void,
                out.as_mut_ptr().cast(),
                out.len(),
                &mut done,
            ) != 0
                && done == out.len()
        }
    }
}

/// The message of a failed read names the page that cannot be read.
#[test]
fn a_failed_read_says_what_the_pages_are() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS};
    unsafe {
        let from = VirtualAlloc(std::ptr::null(), VIEW_TILE, MEM_RESERVE, PAGE_NOACCESS) as usize;
        let to = [0u8; 16];
        let said = read_failure(998, 0, from, to.as_ptr() as usize, 16);
        VirtualFree(from as *mut c_void, 0, MEM_RELEASE);
        assert!(said.contains(&format!("error 998 after 0x0; from {from:#x} state 0x2000")), "{said}");
        assert!(said.contains("again into other memory: 0, 0x0"), "{said}");
    }
}

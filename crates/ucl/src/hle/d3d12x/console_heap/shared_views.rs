//! Shared shader-visible PC view descriptor heap, null-view helpers, memory window UAVs, and range allocation/drain.

use super::*;

/// The shader-visible PC heap of all console view heaps.
pub(super) struct Global {
    pub(super) dev: ID3D12Device,
    pub(super) heap: ID3D12DescriptorHeap,
    pub(super) cpu: u64,
    pub(super) gpu: u64,
    pub(super) inc: u32,
    pub(super) cap: u32,
    pub(super) next: u32,
    /// released ranges (first, count) proven GPU-idle
    pub(super) free: Vec<(u32, u32)>,
    /// released ranges awaiting live GPU queue completion before nulling and entering `free`
    pub(super) retired: VecDeque<RetiredRange<ID3D12Fence>>,
    /// a CPU-only heap of `NULL_BLOCK` null views (even SRV, odd UAV) and its start: copied over
    /// every range of the shared heap that is not handed out (`fill_nulls`)
    pub(super) nulls: Option<(ID3D12DescriptorHeap, u64)>,
    pub(super) leases: PublishLeases,
}

// D3D12 descriptor heaps and devices are free-threaded
unsafe impl Send for Global {}

pub(super) static GLOBAL: Mutex<Option<Global>> = Mutex::new(None);
static GLOBAL_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// descriptors of the shared heap at most (the GPU may take more: OPTIONS19)
pub const GLOBAL_MAX: u32 = 1_000_000;
// (one million: what every resource binding tier 2+ GPU takes. The translated shaders accept a
// T# index only below it (`gpu::dxil::lower_image::VIEW_HEAP_MAX_SRV`), so the heap must never be
// smaller than that bound: an index past the heap's end hangs NVIDIA GPUs, which took 1 000 000
// while the bound was 2^21 – a raw console T# of a texture at 256–512 MB passed it.)

/// null views in the CPU-only heap the shared heap's free ranges are filled from
pub(super) const NULL_BLOCK: u32 = 4096;

/// Copy null views (`nulls`, a CPU-only heap of `NULL_BLOCK` of them, even SRV, odd UAV) over
/// descriptors `from..to` of the heap at `cpu`, a block at a time; an odd `from` starts from
/// the block's first UAV, so every even descriptor stays an SRV and every odd one a UAV, as the
/// SRV / UAV pair of a console slot.
pub(super) unsafe fn fill_nulls(dev: &ID3D12Device, cpu: u64, inc: u32, from: u32, to: u32, nulls: u64) {
    let mut at = from;
    while at < to {
        let skew = at % 2;
        let n = (NULL_BLOCK - skew).min(to - at);
        copy_views(dev, n, cpu + at as u64 * inc as u64, nulls + skew as u64 * inc as u64);
        at += n;
    }
}

/// CopyDescriptorsSimple of `n` view descriptors, past UCL's hook of an adopted device (which
/// looks up the console heaps for each call: `HEAPS`, then `GLOBAL`), so that it can be made
/// with `SLOT_WRITES` held.
pub(super) unsafe fn copy_views(dev: &ID3D12Device, n: u32, dst: u64, src: u64) {
    let raw = dev.as_raw();
    if super::super::real::is_adopted(raw) {
        let f: unsafe extern "system" fn(*mut std::ffi::c_void, u32, u64, u64, u32) = std::mem::transmute(super::super::real::orig_fn(raw, 24));
        return f(raw, n, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32);
    }
    dev.CopyDescriptorsSimple(n, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dst as usize }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: src as usize }, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

/// Shared heap target for null-view writes: the device, the shared heap's start and increment,
/// and the optional CPU-only null-view source heap (None: no shared heap). Keeps the source heap
/// owner alive across `fill_nulls` when present; when `nulls` is `None`, callers fall back to
/// parity-correct direct native null writes (`write_null_views`).
pub(super) fn global_null_target() -> Option<(ID3D12Device, u64, u32, Option<(ID3D12DescriptorHeap, u64)>)> {
    GLOBAL.lock().unwrap().as_ref().map(|s| (s.dev.clone(), s.cpu, s.inc, s.nulls.as_ref().map(|(h, at)| (h.clone(), *at))))
}

/// CPU-only null-view heap and its start handle (`GLOBAL.nulls`). Keeping the heap owner alive
/// across `fill_nulls` guarantees the source descriptors remain valid outside `GLOBAL`.
pub(super) fn null_heap() -> Option<(ID3D12DescriptorHeap, u64)> {
    GLOBAL.lock().unwrap().as_ref().and_then(|s| s.nulls.as_ref().map(|(h, at)| (h.clone(), *at)))
}

/// CPU-only null-view heap and its start handle (`GLOBAL.nulls`) when `GLOBAL` belongs to `dev`.
/// Never hands out device A's null-source block to a different device B (D3D12 descriptors and
/// handle increments are device-specific).
fn null_heap_for(dev: &ID3D12Device) -> Option<(ID3D12DescriptorHeap, u64)> {
    let raw = dev.as_raw();
    GLOBAL.lock().unwrap().as_ref().and_then(|s| {
        (s.dev.as_raw() == raw)
            .then(|| s.nulls.as_ref().map(|(h, at)| (h.clone(), *at)))
            .flatten()
    })
}

/// Populate `from..to` descriptors of the heap at `cpu` with parity-correct null SRV/UAV views
/// (`fill_nulls` when a CPU null-view block is available, or `write_null_views` past device hooks
/// otherwise).
pub(super) unsafe fn fill_or_write_nulls(dev: &ID3D12Device, cpu: u64, inc: u32, from: u32, to: u32, nulls: Option<u64>) {
    if let Some(nat) = nulls {
        fill_nulls(dev, cpu, inc, from, to, nat);
    } else {
        write_null_views(dev, cpu, inc, from, to);
    }
}

/// Populate `count` view descriptors starting at `cpu` with parity-correct null SRV/UAV pairs
/// (`fill_nulls` from `GLOBAL.nulls` when present on the same device, or `write_null_views` past
/// device hooks otherwise).
pub(in crate::hle::d3d12x) unsafe fn fill_null_descriptors(dev: &ID3D12Device, cpu: u64, inc: u32, count: u32) {
    let nulls = null_heap_for(dev);
    fill_or_write_nulls(dev, cpu, inc, 0, count, nulls.as_ref().map(|&(_, at)| at));
}

/// view slots per page of a heap's place in the shared heap (2 PC descriptors each)
pub const PAGE_SLOTS: u32 = 256;
/// a page with no place in the shared heap yet
pub(super) const UNMAPPED: u32 = u32::MAX;

/// PC descriptors of page `p` of a heap of `n` slots: 2 per slot, and the last page only as
/// long as the heap (a heap of a few slots takes a few descriptors, not a whole page's).
pub(super) fn page_descriptors(n: u32, p: u32) -> u32 {
    2 * n.saturating_sub(p * PAGE_SLOTS).clamp(1, PAGE_SLOTS)
}

/// A first-fit range of `count` in `free` (kept sorted and disjoint), else at `next` below `cap`.
/// A freed range ending at the cursor is contiguous with the tail: take it and bump over into the tail.
pub(super) fn take_range(free: &mut Vec<(u32, u32)>, next: &mut u32, cap: u32, count: u32) -> Option<u32> {
    if let Some(i) = free.iter().position(|&(_, n)| n >= count) {
        let (f, n) = free[i];
        if n == count {
            free.remove(i);
        } else {
            free[i] = (f + count, n - count);
        }
        return Some(f);
    }
    // no single freed range is big enough: one ending at the cursor continues into the tail
    if let Some(i) = free.iter().position(|&(f, n)| f + n == *next && (n as u64 + (cap - *next) as u64) >= count as u64) {
        let (f, n) = free[i];
        free.remove(i);
        *next += count - n;
        return Some(f);
    }
    if cap - *next < count {
        return None;
    }
    *next += count;
    Some(*next - count)
}

/// Descriptors of the shared heap on `dev`: what it takes (OPTIONS19; 1 000 000 without it), at
/// most `GLOBAL_MAX`.
pub(super) unsafe fn global_cap(dev: &ID3D12Device) -> u32 {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
    let max = if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS19, &mut o as *mut _ as *mut std::ffi::c_void, std::mem::size_of_val(&o) as u32).is_ok() && o.MaxViewDescriptorHeapSize > 0 {
        o.MaxViewDescriptorHeapSize
    } else {
        1_000_000
    };
    max.min(GLOBAL_MAX)
}

/// The shared shader-visible heap, made on first use. False: there is none (it could not be
/// made) – view heaps then keep their own.
pub unsafe fn shared_heap(dev: &ID3D12Device) -> bool {
    {
        let g = GLOBAL.lock().unwrap();
        if g.is_some() {
            return true;
        }
        if GLOBAL_FAILED.load(Relaxed) {
            return false;
        }
    }
    // Made and filled without `GLOBAL` held: the device may be adopted, and its descriptor hooks
    // look up the console heaps (`HEAPS`, then `GLOBAL`). Two threads that get here at once both
    // make one; the first to store it wins.
    let cap = global_cap(dev);
    let d = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: cap, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 };
    let heap = match dev.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&d) {
        Ok(h) => h,
        Err(e) => {
            GLOBAL_FAILED.store(true, Relaxed);
            crate::xlog_warn!("console descriptor heaps: no shared shader-visible heap of {cap} ({e}) – each keeps its own");
            return false;
        }
    };
    let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr as u64;
    let start = std::time::Instant::now();
    null_views(dev, cpu, inc);
    // D3D12 leaves a new heap's descriptors undefined: every one UCL has not handed out holds a
    // null view, so an index a shader takes from a stale or garbage T# reads zeros, never a
    // descriptor of whatever the memory held (the memory windows' views come over theirs next).
    let d = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: NULL_BLOCK, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 };
    let nulls = dev.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&d).ok().map(|h| {
        let at = h.GetCPUDescriptorHandleForHeapStart().ptr as u64;
        null_views_in(dev, at, inc, NULL_BLOCK as u64);
        fill_nulls(dev, cpu, inc, crate::gpu::recomp::MEM_HEAP_BASE, cap, at);
        (h, at)
    });
    if nulls.is_none() {
        write_null_views(dev, cpu, inc, crate::gpu::recomp::MEM_HEAP_BASE, cap);
    }
    // Write the two out-of-layout raw-buffer null UAVs AFTER the rest-of-heap fill so neither
    // `fill_nulls` nor `write_null_views` (both covering `MEM_HEAP_BASE..cap`) ever overwrites
    // `MEM_NULL_LOAD`/`MEM_NULL_STORE` with Texture2D null descriptors.
    null_window_views(dev, cpu, inc);
    if crate::gpu::recomp::pso::part_guard() && !part_mask_view(dev, cpu, inc) {
        // without its mask every guarded access would read zero: the switch form has no guard
        crate::xlog_warn!("memory windows: no buffer for the ready mask, so not from the shared descriptor heap");
        WINDOW_VIEWS_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    crate::xlog_info!(
        "console descriptor heaps: one shader-visible PC heap of {cap} view descriptors for all of them ({})",
        if nulls.is_some() {
            format!("null views in the rest, {} ms", start.elapsed().as_millis())
        } else {
            format!("null views in the rest via direct writes, {} ms", start.elapsed().as_millis())
        }
    );
    if cap < GLOBAL_MAX {
        crate::xlog_warn!(
            "console descriptor heaps: the shared view heap has {cap} descriptors, fewer than the {GLOBAL_MAX} translated shaders allow for: a texture whose T# index is from {cap} to {} reads past the heap's end (their guard does not cover that)",
            GLOBAL_MAX - 1
        );
    }
    let mut g = GLOBAL.lock().unwrap();
    if g.is_none() {
        *g = Some(Global {
            dev: dev.clone(),
            cpu,
            gpu: heap.GetGPUDescriptorHandleForHeapStart().ptr,
            inc,
            heap,
            cap,
            // the memory windows, their two out-of-range null UAVs and the ready mask come first
            // (a console slot takes two: its SRV at an even index, its UAV after it)
            next: (crate::gpu::recomp::PART_MASK + 1).next_multiple_of(2),
            free: Vec::new(),
            retired: VecDeque::new(),
            nulls,
            leases: PublishLeases::default(),
        });
    }
    true
}

/// Null views at descriptors `0..MEM_HEAP_BASE` of the shared heap (an SRV / UAV pair per
/// console slot: even SRV, odd UAV), where shaders land for a T# of zeros (word 0, the PC index,
/// is 0): they read zeros there rather than whatever an unwritten descriptor holds.
pub(super) unsafe fn null_views(dev: &ID3D12Device, cpu: u64, inc: u32) {
    null_views_in(dev, cpu, inc, crate::gpu::recomp::MEM_HEAP_BASE as u64)
}

/// Write null views directly over descriptors `from..to` of the heap at `cpu` (even index ->
/// null SRV, odd index -> null UAV). When `dev` is adopted, calls `orig_fn` (#18/#19) directly so
/// UCL's descriptor hooks (`slot()`, `api_cost`, `SLOT_WRITES`) are never re-entered.
pub(super) unsafe fn write_null_views(dev: &ID3D12Device, cpu: u64, inc: u32, from: u32, to: u32) {
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
    };
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
    };
    let raw = dev.as_raw();
    if super::super::real::is_adopted(raw) {
        let create_srv: unsafe extern "system" fn(*mut std::ffi::c_void, *mut std::ffi::c_void, *const D3D12_SHADER_RESOURCE_VIEW_DESC, u64) =
            std::mem::transmute(super::super::real::orig_fn(raw, 18));
        let create_uav: unsafe extern "system" fn(*mut std::ffi::c_void, *mut std::ffi::c_void, *mut std::ffi::c_void, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, u64) =
            std::mem::transmute(super::super::real::orig_fn(raw, 19));
        for idx in from..to {
            let at = cpu + idx as u64 * inc as u64;
            if idx % 2 == 0 {
                create_srv(raw, std::ptr::null_mut(), &srv, at);
            } else {
                create_uav(raw, std::ptr::null_mut(), std::ptr::null_mut(), &uav, at);
            }
        }
        return;
    }
    for idx in from..to {
        let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: (cpu + idx as u64 * inc as u64) as usize };
        if idx % 2 == 0 {
            dev.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&srv), at);
        } else {
            dev.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&uav), at);
        }
    }
}

/// `n` null views from `cpu`: even SRV, odd UAV (`null_views`).
pub(super) unsafe fn null_views_in(dev: &ID3D12Device, cpu: u64, inc: u32, n: u64) {
    write_null_views(dev, cpu, inc, 0, u32::try_from(n).unwrap_or(u32::MAX));
}

/// Null raw UAVs used by heap-window accessors for out-of-layout loads and stores.
unsafe fn null_window_views(dev: &ID3D12Device, cpu: u64, inc: u32) {
    let raw = dev.as_raw();
    let desc = crate::gpu::recomp::runner::raw_window_uav(4);
    if super::super::real::is_adopted(raw) {
        let create_uav: unsafe extern "system" fn(*mut std::ffi::c_void, *mut std::ffi::c_void, *mut std::ffi::c_void, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, u64) =
            std::mem::transmute(super::super::real::orig_fn(raw, 19));
        for idx in [crate::gpu::recomp::MEM_NULL_LOAD, crate::gpu::recomp::MEM_NULL_STORE] {
            let at = cpu + idx as u64 * inc as u64;
            create_uav(raw, std::ptr::null_mut(), std::ptr::null_mut(), &desc, at);
        }
        return;
    }
    for idx in [crate::gpu::recomp::MEM_NULL_LOAD, crate::gpu::recomp::MEM_NULL_STORE] {
        let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: (cpu + idx as u64 * inc as u64) as usize };
        dev.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        );
    }
}

/// The view windows' ready mask at `PART_MASK` (`pso::part_guard`), a small upload buffer kept for
/// the process. Every part is ready, unless the windows are mapped in parts (`view_parts`).
unsafe fn part_mask_view(dev: &ID3D12Device, cpu: u64, inc: u32) -> bool {
    let raw = dev.as_raw();
    let adopted = super::super::real::is_adopted(raw);
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 256,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    // an adopted device's own functions: UCL's hooks would place the buffer in the title's memory
    let buf = if adopted {
        type Create = unsafe extern "system" fn(
            *mut std::ffi::c_void,
            *const D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_FLAGS,
            *const D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_STATES,
            *const D3D12_CLEAR_VALUE,
            *const windows::core::GUID,
            *mut *mut std::ffi::c_void,
        ) -> windows::core::HRESULT;
        let create: Create = std::mem::transmute(super::super::real::orig_fn(raw, 27));
        let mut p = std::ptr::null_mut();
        let hr = create(raw, &props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, std::ptr::null(), &ID3D12Resource::IID, &mut p);
        (hr.is_ok() && !p.is_null()).then(|| ID3D12Resource::from_raw(p))
    } else {
        let mut r: Option<ID3D12Resource> = None;
        let _ = dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut r);
        r
    };
    let Some(buf) = buf else { return false };
    let mut p = std::ptr::null_mut();
    if buf.Map(0, None, Some(&mut p)).is_err() || p.is_null() {
        return false;
    }
    p.cast::<[u32; 4]>().write([u32::MAX; 4]);
    if let Some(parts) = super::super::view_parts::global() {
        // (stays mapped: a part's bit is set when the part is)
        let views = std::array::from_fn(|i| {
            crate::gpu::uma::get().is_some_and(|u| u.is_view_window(crate::gpu::recomp::GUARDED_FIRST as usize + i))
        });
        parts.attach_mask(p.cast(), views);
    } else {
        buf.Unmap(0, None);
    }
    let srv = crate::gpu::recomp::runner::part_mask_srv();
    let at = cpu + crate::gpu::recomp::PART_MASK as u64 * inc as u64;
    if adopted {
        let create_srv: unsafe extern "system" fn(*mut std::ffi::c_void, *mut std::ffi::c_void, *const D3D12_SHADER_RESOURCE_VIEW_DESC, u64) =
            std::mem::transmute(super::super::real::orig_fn(raw, 18));
        create_srv(raw, buf.as_raw(), &srv, at);
    } else {
        dev.CreateShaderResourceView(&buf, Some(&srv), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at as usize });
    }
    crate::xlog_info!("memory windows: accesses into the view windows look at a ready mask (UCL_PART_GUARD)");
    // the heap refers to it for the life of the process
    std::mem::forget(buf);
    true
}

static WINDOW_VIEWS_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the memory windows could not be put in the shared heap (`set_window_views`):
/// translated shaders then switch over root UAVs (`pso::heap_windows`).
pub fn window_views_failed() -> bool {
    WINDOW_VIEWS_FAILED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The memory windows' buffers `(resource, bytes)` as raw UAVs at `MEM_HEAP_BASE + k` of the
/// shared heap, made now if need be (`Options::heap_windows`: shaders take window k from there).
/// Active windows (`bytes > 0`) in wider layouts (8 / 16) must all have a valid buffer; a slot
/// without one (`(0, 0)`: a window with no memory) gets a null raw UAV – shaders read 0 there and
/// their stores go nowhere. (It once aliased window 0: what was at such an address read window
/// 0's bytes, and GPU writes there overwrote its descriptor heaps.)
pub unsafe fn set_window_views(dev: &ID3D12Device, windows: &[(usize, usize)]) -> bool {
    let count = windows.len().max(crate::gpu::uma::MAX_WINDOWS);
    let complete = count <= crate::gpu::uma::MAX_WINDOWS || windows.iter().all(|&(raw, bytes)| raw != 0 || bytes == 0);
    let ok = count <= crate::gpu::uma::MAX_HEAP_WINDOWS && complete && windows.first().is_some_and(|w| w.0 != 0) && shared_heap(dev) && {
        let (device, cpu, inc) = {
            let g = GLOBAL.lock().unwrap();
            let s = g.as_ref().unwrap();
            (s.dev.clone(), s.cpu, s.inc)
        };
        // The device may be adopted: its UAV hook re-enters descriptor bookkeeping.
        for k in 0..count {
            let (raw, bytes) = windows.get(k).copied().unwrap_or((0, 0));
            let raw = raw as *mut std::ffi::c_void;
            let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: (cpu + (crate::gpu::recomp::MEM_HEAP_BASE as u64 + k as u64) * inc as u64) as usize };
            match ID3D12Resource::from_raw_borrowed(&raw) {
                Some(r) => device.CreateUnorderedAccessView(r, None::<&ID3D12Resource>, Some(&crate::gpu::recomp::runner::raw_window_uav(bytes as u64)), at),
                None => device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&crate::gpu::recomp::runner::raw_window_uav(crate::gpu::uma::MAX_SIZE as u64)),
                    at,
                ),
            }
        }
        true
    };
    if !ok {
        WINDOW_VIEWS_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
        crate::xlog_warn!("memory windows: could not bind {count} window(s) in the shared descriptor heap");
    }
    ok
}

/// Update a single memory window descriptor (`MEM_HEAP_BASE + k`) in the shared heap after a
/// deferred sparse/view window is materialized on demand. Never holds `GLOBAL` during the device
/// call because an adopted device's UAV hook may re-enter descriptor bookkeeping.
pub unsafe fn set_window_view(k: usize, raw: usize, bytes: usize) -> bool {
    if k >= crate::gpu::uma::MAX_HEAP_WINDOWS || raw == 0 || bytes == 0 {
        return false;
    }
    let Some((device, cpu, inc)) = GLOBAL.lock().unwrap().as_ref().map(|s| (s.dev.clone(), s.cpu, s.inc)) else {
        return false;
    };
    let raw = raw as *mut std::ffi::c_void;
    let Some(r) = ID3D12Resource::from_raw_borrowed(&raw) else {
        return false;
    };
    let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: (cpu + (crate::gpu::recomp::MEM_HEAP_BASE as u64 + k as u64) * inc as u64) as usize };
    device.CreateUnorderedAccessView(r, None::<&ID3D12Resource>, Some(&crate::gpu::recomp::runner::raw_window_uav(bytes as u64)), at);
    true
}

/// `count` descriptors of the shared heap: the index of the first. None: no shared heap, or
/// no room left in it.
pub(super) fn reserve_global(count: u32) -> Option<u32> {
    let mut g = GLOBAL.lock().unwrap();
    let s = g.as_mut()?;
    let (cap, mut next) = (s.cap, s.next);
    let r = take_range(&mut s.free, &mut next, cap, count);
    s.next = next;
    let used = in_use(s.next, &s.free);
    if r.is_some() {
        let placed = PAGES_PLACED.fetch_add(1, Relaxed) + 1;
        let marks = marks_passed(used, cap);
        if marks > FILL_SAID.fetch_max(marks, Relaxed) {
            crate::xlog_info!("console descriptor heaps: the shared heap is past {} % full: {used} of its {cap} descriptors in use, {placed} pages placed", FILL_MARKS[marks - 1]);
        }
    } else {
        let n = NO_ROOM.fetch_add(1, Relaxed) + 1;
        if n.is_power_of_two() {
            crate::xlog_warn!(
                "console descriptor heaps: the shared heap ({cap}) is full – a page of slots found no place there ({n} times so far; {used} descriptors in use, {} pages placed): those slots name the null views at 0 / 1, shaders see none of their views",
                PAGES_PLACED.load(Relaxed)
            );
        }
    }
    r
}

/// Pages that asked for a place in the shared heap and found no room (each try counts).
pub(super) static NO_ROOM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Pages of console heaps with a place in the shared heap now.
pub(super) static PAGES_PLACED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// How many of `FILL_MARKS` the log has said the shared heap passed.
pub(super) static FILL_SAID: AtomicUsize = AtomicUsize::new(0);

/// How full the shared heap is said to be in the log (percent), each once, the first time.
pub(super) const FILL_MARKS: [u32; 3] = [50, 75, 90];

/// Descriptors of the shared heap handed out: those below the cursor `next` but the released
/// ranges in `free` (the null views and the memory windows at its start count).
pub(super) fn in_use(next: u32, free: &[(u32, u32)]) -> u32 {
    next.saturating_sub(free.iter().map(|&(_, n)| n).sum())
}

/// How many of `FILL_MARKS` `used` descriptors of a shared heap of `cap` are past.
pub(super) fn marks_passed(used: u32, cap: u32) -> usize {
    FILL_MARKS.iter().filter(|&&m| used as u64 * 100 > m as u64 * cap as u64).count()
}

/// The place in the shared heap of the page slot `k` of `h` is in – (index of the page's
/// first SRV there, the page's first slot) – given now if the page has none yet. None: the
/// heap is not in the shared heap, or that is full.
pub(super) fn page_of(h: &mut Heap, k: u32) -> Option<(u32, u32)> {
    let p = (k / PAGE_SLOTS) as usize;
    let mut first = *h.pages.get(p)?;
    if first == UNMAPPED {
        first = reserve_global(page_descriptors(h.n, p as u32))?;
        h.pages[p] = first;
    }
    Some((first, p as u32 * PAGE_SLOTS))
}

#[derive(Clone, Copy)]
enum DrainBudget {
    Full,
    Incremental,
}

fn snapshot_candidate_fences(
    retired: &VecDeque<RetiredRange<ID3D12Fence>>,
    limit: Option<usize>,
    out: &mut Vec<ID3D12Fence>,
) {
    let max_healthy = limit.unwrap_or(usize::MAX);
    let mut seen_healthy = 0usize;
    for r in retired {
        if seen_healthy >= max_healthy {
            break;
        }
        if let Some(marks) = r.marks.as_ref() {
            for (f, _) in marks {
                out.push(f.clone());
            }
            seen_healthy += 1;
        }
    }
}

fn null_ready_ranges(dev: &ID3D12Device, cpu: u64, inc: u32, nulls: Option<u64>, ready: &[(u32, u32)]) {
    let _w = SLOT_WRITES.lock().unwrap();
    let track_named = super::super::real::view_at_release_active();
    let mut deltas = Vec::new();
    for &(first, count) in ready {
        unsafe { fill_or_write_nulls(dev, cpu, inc, first, first + count, nulls) };
        if let Some(n) = NAMES.get() {
            let d = n.clear_collecting(first, first + count, track_named);
            if track_named {
                deltas.extend(d);
            }
        }
    }
    if !deltas.is_empty() {
        super::super::real::view_at_apply_named_deltas(&deltas);
    }
}

/// Non-blocking incremental off-lock sweep for hot callers (`slot()`, `release_global()`):
/// acquires the `AtomicBool` guard + `GLOBAL_DRAIN.try_lock()` without stalling concurrent
/// threads, polls fence values outside `GLOBAL`, drains at most `ceil(allocated_pages / 4)`
/// ranges per pass, and drops all extracted COM fence refs strictly outside every lock.
pub(super) fn try_drain_global_retired_incremental() -> bool {
    unsafe { try_sweep_retained_in_flight_fences() };
    if !GLOBAL_RETIRED.load(Acquire) {
        return false;
    }
    let before_seq = GLOBAL_DRAIN_SEQ.load(Acquire);
    drain_global_retired_core(before_seq, DrainBudget::Incremental, false, null_ready_ranges)
}

/// Move completed `GLOBAL.retired` ranges to `GLOBAL.free`, nulling their view descriptors and
/// clearing `NAMES` under `SLOT_WRITES` before another heap can allocate them. Must be called
/// outside `SLOT_WRITES`, `HEAPS`, and `GLOBAL`.
pub(super) fn drain_global_retired() -> bool {
    drain_global_retired_since(GLOBAL_DRAIN_SEQ.load(Acquire))
}

pub(super) fn drain_global_retired_since(before_seq: u64) -> bool {
    drain_global_retired_with(before_seq, null_ready_ranges)
}

pub(super) fn drain_global_retired_with(
    before_seq: u64,
    on_nulls: impl FnOnce(&ID3D12Device, u64, u32, Option<u64>, &[(u32, u32)]),
) -> bool {
    unsafe { sweep_retained_in_flight_fences() };
    if !GLOBAL_RETIRED.load(Acquire) {
        return GLOBAL_DRAIN_SEQ.load(Acquire) != before_seq;
    }
    drain_global_retired_core(before_seq, DrainBudget::Full, true, on_nulls)
}

fn drain_global_retired_core(
    before_seq: u64,
    budget: DrainBudget,
    blocking: bool,
    on_nulls: impl FnOnce(&ID3D12Device, u64, u32, Option<u64>, &[(u32, u32)]),
) -> bool {
    // Declared BEFORE `_sweep` and `_drain` so all COM fence references drop strictly AFTER every
    // lock/guard is released (including on early returns and panic unwinds).
    let mut snapshot_fences: Vec<ID3D12Fence> = Vec::new();
    let mut retired_marks: Vec<Vec<(ID3D12Fence, u64)>> = Vec::new();
    let _sweep = if blocking {
        None
    } else {
        match SweepGuard::try_acquire(&GLOBAL_SWEEP_ACTIVE) {
            Some(g) => Some(g),
            None => return false,
        }
    };
    let _drain = if blocking {
        GLOBAL_DRAIN.lock().unwrap()
    } else {
        match GLOBAL_DRAIN.try_lock() {
            Ok(g) => g,
            Err(_) => return false,
        }
    };
    // Phase 1: snapshot candidate fence refs under a brief `GLOBAL` lock.
    let limit = {
        let g = GLOBAL.lock().unwrap();
        let Some(s) = g.as_ref() else {
            GLOBAL_RETIRED.store(false, Release);
            return GLOBAL_DRAIN_SEQ.load(Acquire) != before_seq;
        };
        if s.retired.is_empty() {
            GLOBAL_RETIRED.store(false, Release);
            return GLOBAL_DRAIN_SEQ.load(Acquire) != before_seq;
        }
        let limit = match budget {
            DrainBudget::Full => None,
            DrainBudget::Incremental => {
                Some(incremental_sweep_budget(PAGES_PLACED.load(Relaxed) as usize, s.retired.len()))
            }
        };
        snapshot_candidate_fences(&s.retired, limit, &mut snapshot_fences);
        limit
    };
    // Phase 2: poll `GetCompletedValue` strictly outside `GLOBAL` (keeping `snapshot_fences` alive
    // through Phase 3 prevents raw-pointer ABA on `completed_map`).
    let mut completed_map: std::collections::HashMap<usize, u64> =
        std::collections::HashMap::with_capacity(snapshot_fences.len());
    for f in &snapshot_fences {
        let raw = f.as_raw() as usize;
        if !completed_map.contains_key(&raw) {
            let val = unsafe { super::super::real::fence_completed(f) };
            completed_map.insert(raw, val);
        }
    }
    // Phase 3: pop ready ranges and extract their COM fence refs under a brief `GLOBAL` lock.
    let (ready, target) = {
        let mut g = GLOBAL.lock().unwrap();
        let Some(s) = g.as_mut() else {
            GLOBAL_RETIRED.store(false, Release);
            return GLOBAL_DRAIN_SEQ.load(Acquire) != before_seq;
        };
        let (completed, popped_marks) = pop_ready_ranges_extracting(&mut s.retired, limit, |f| {
            completed_map.get(&(f.as_raw() as usize)).copied().unwrap_or(0)
        });
        retired_marks.extend(popped_marks);
        if completed.is_empty() {
            GLOBAL_RETIRED.store(!s.retired.is_empty(), Release);
            return GLOBAL_DRAIN_SEQ.load(Acquire) != before_seq;
        }
        // Any range still covered by an active `PublishLease` is deferred here so
        // `finish_global_leases` nulls it AFTER that racing publication finishes instead of drain
        // nulling before the publisher copies a live view into the soon-freed range.
        let mut ready = Vec::with_capacity(completed.len());
        let mut deferred_any = false;
        for (first, count) in completed {
            if s.leases.defer_if_leased(first, count) {
                deferred_any = true;
            } else {
                ready.push((first, count));
            }
        }
        if ready.is_empty() {
            GLOBAL_RETIRED.store(!s.retired.is_empty(), Release);
            return deferred_any || GLOBAL_DRAIN_SEQ.load(Acquire) != before_seq;
        }
        // Keep `GLOBAL_RETIRED` true across nulling until `merge_release` completes.
        let target = (s.dev.clone(), s.cpu, s.inc, s.nulls.as_ref().map(|(h, at)| (h.clone(), *at)));
        (ready, target)
    };
    let (dev, cpu, inc, nulls) = target;
    on_nulls(&dev, cpu, inc, nulls.as_ref().map(|&(_, at)| at), &ready);
    drop((nulls, dev));
    if let Some(s) = GLOBAL.lock().unwrap().as_mut() {
        for (first, count) in ready {
            s.leases.release_range(&mut s.free, first, count);
        }
        GLOBAL_DRAIN_SEQ.fetch_add(1, Release);
        GLOBAL_RETIRED.store(!s.retired.is_empty(), Release);
    } else {
        GLOBAL_RETIRED.store(false, Release);
    }
    drop(_drain);
    drop(_sweep);
    drop(retired_marks);
    drop(snapshot_fences);
    true
}

/// The shared range starting at `first` (`count` descriptors) is quarantined behind active GPU
/// queues before its views are made null views and it returns to `free`, preventing overwrites
/// of live shader-visible descriptors.
pub fn release_global(first: u32, count: u32) {
    if count == 0 {
        return;
    }
    let dev = GLOBAL.lock().unwrap().as_ref().map(|s| s.dev.clone());
    let Some(dev) = dev else { return };
    let marks = unsafe { signal_live_queues_for(&dev) };
    if marks.as_ref().is_some_and(Vec::is_empty) {
        let target = {
            let mut g = GLOBAL.lock().unwrap();
            let Some(s) = g.as_mut() else { return };
            if s.leases.defer_if_leased(first, count) {
                None
            } else {
                Some((s.dev.clone(), s.cpu, s.inc, s.nulls.as_ref().map(|(h, at)| (h.clone(), *at))))
            }
        };
        if let Some((dev, cpu, inc, nulls)) = target {
            // (the range is still the released heap's and no publish lease overlaps it)
            {
                let _w = SLOT_WRITES.lock().unwrap();
                unsafe { fill_or_write_nulls(&dev, cpu, inc, first, first + count, nulls.as_ref().map(|&(_, at)| at)) };
                if let Some(n) = NAMES.get() {
                    let deltas = n.clear_collecting(first, first + count, super::super::real::view_at_release_active());
                    if !deltas.is_empty() {
                        super::super::real::view_at_apply_named_deltas(&deltas);
                    }
                }
            }
            drop((nulls, dev));
            if let Some(s) = GLOBAL.lock().unwrap().as_mut() {
                s.leases.release_range(&mut s.free, first, count);
                GLOBAL_DRAIN_SEQ.fetch_add(1, Release);
            }
        }
        drop(dev);
        if inc_desc_sweep_enabled() {
            try_drain_global_retired_incremental();
        } else {
            drain_global_retired();
        }
        return;
    }
    let dropped_marks = {
        let mut g = GLOBAL.lock().unwrap();
        if let Some(s) = g.as_mut() {
            s.retired.push_back(RetiredRange { first, count, marks });
            GLOBAL_RETIRED.store(true, Release);
            None
        } else {
            marks
        }
    };
    drop(dropped_marks);
    drop(dev);
    if inc_desc_sweep_enabled() {
        try_drain_global_retired_incremental();
    } else {
        drain_global_retired();
    }
}

/// Add a released range to `free` (kept sorted and disjoint), coalescing adjacent or overlapping
/// ranges in place with `O(log n)` `partition_point` lookup.
pub(super) fn merge_release(free: &mut Vec<(u32, u32)>, first: u32, count: u32) {
    if count == 0 {
        return;
    }
    let end = first.saturating_add(count);
    let idx = free.partition_point(|&(f, _)| f <= first);
    let start_idx = if idx > 0 && free[idx - 1].0.saturating_add(free[idx - 1].1) >= first {
        idx - 1
    } else {
        idx
    };
    let mut merged_start = first;
    let mut merged_end = end;
    let mut end_idx = start_idx;
    while end_idx < free.len() && free[end_idx].0 <= merged_end {
        let (f, n) = free[end_idx];
        merged_start = merged_start.min(f);
        merged_end = merged_end.max(f.saturating_add(n));
        end_idx += 1;
    }
    let merged = (merged_start, merged_end - merged_start);
    match end_idx - start_idx {
        0 => free.insert(start_idx, merged),
        1 => free[start_idx] = merged,
        _ => {
            free[start_idx] = merged;
            free.drain((start_idx + 1)..end_idx);
        }
    }
}

/// The shader-visible PC heap lists bind for view descriptors (None: none shared).
pub fn global_heap() -> Option<ID3D12DescriptorHeap> {
    GLOBAL.lock().unwrap().as_ref().map(|s| s.heap.clone())
}

/// Whether `obj` (a title's view heap) has its descriptors in the shared heap.
pub fn in_global(obj: usize) -> bool {
    HEAPS.read().unwrap().iter().any(|h| h.obj == obj && !h.sampler && !h.pages.is_empty())
}

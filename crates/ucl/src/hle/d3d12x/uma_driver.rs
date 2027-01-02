//! A coherent UMA window in the driver's memory instead of the title's own pages opened with
//! `OpenExistingHeapFromAddress`. On NVIDIA, GPU loads and atomics on the imported pages ran 8-22x
//! slower than on a driver CUSTOM L0 heap, and a whole-frame replay ran window 3's programs 4-270x
//! faster from such a heap. The title keeps its addresses: the window's pages are copied out, the
//! window is released, every other large free stretch of address space is reserved for a moment,
//! so the driver's CPU mapping of the new heap can only land in the hole the window left, and the
//! pages go back. When the mapping lands anywhere else, the window is made again and imported as
//! before. The heap is made with write watch (`D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH`), so the window
//! stays in `Uma::watch_regions` and the title's CPU writes reach its textures as before; a driver
//! that refuses it, or whose mapping `GetWriteWatch` cannot read, keeps the import.
//!
//!
//! `mixed:<start_mb>:<size_mb>[,...]` makes the window several driver heaps instead of one: each
//! range a `GPU_UPLOAD` heap (video memory the CPU writes through the BAR; on NVIDIA it stays in
//! video memory up to 2 GiB) and the rest CUSTOM write-back L0 heaps, each segment's CPU mapping at
//! its place in the window and one reserved buffer over all of them on the GPU
//! (`UpdateTileMappings`). The `GPU_UPLOAD` segments are not write-watched (write-combined pages
//! refuse the watch trap's read-only protection); the title texture code reads them through a copy
//! on the GPU (`read_vram_bytes`).
//!
//! `UCL_UMA_DRIVER`: `custom` or `1` on, `mixed:...` on with the ranges above, `0` off; unset: on
//! (one CUSTOM heap) for an NVIDIA adapter outside Wine.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows_sys::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_FREE, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS,
    PAGE_READWRITE,
};

const MEM_WRITE_WATCH: u32 = 0x20_0000;
const TILE: usize = 0x1_0000;

#[link(name = "kernel32")]
extern "system" {
    fn GetWriteWatch(flags: u32, base: *const c_void, size: usize, addresses: *mut *mut c_void, count: *mut usize, granularity: *mut u32) -> u32;
    fn ResetWriteWatch(base: *const c_void, size: usize) -> u32;
}

/// Whether the coherent windows of `device` become driver heaps (see the module's comment).
pub(super) fn wanted(device: &ID3D12Device) -> bool {
    decide(std::env::var("UCL_UMA_DRIVER").ok().as_deref(), crate::util::under_wine, || vendor(device))
}

/// `wanted` from the switch's value, whether the process runs under Wine and the adapter's vendor.
fn decide(switch: Option<&str>, wine: impl FnOnce() -> bool, vendor: impl FnOnce() -> Option<u32>) -> bool {
    match switch.map(str::trim) {
        Some("custom" | "1") => true,
        Some(s) if s.starts_with("mixed:") => true,
        Some("0") => false,
        _ => !wine() && vendor() == Some(0x10DE),
    }
}

/// `UCL_UMA_DRIVER=mixed:<start_mb>:<size_mb>[,...]`: the window's `GPU_UPLOAD` ranges
/// `(start, len)` in bytes, in order; None for any other value.
fn mixed_ranges() -> Option<Vec<(usize, usize)>> {
    parse_mixed(&std::env::var("UCL_UMA_DRIVER").ok()?)
}

fn parse_mixed(raw: &str) -> Option<Vec<(usize, usize)>> {
    let list = raw.trim().strip_prefix("mixed:")?;
    let mut ranges = Vec::new();
    for part in list.split(',') {
        let (a, b) = part.trim().split_once(':')?;
        let (start_mb, size_mb): (usize, usize) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
        if size_mb != 0 {
            ranges.push((start_mb << 20, size_mb << 20));
        }
    }
    ranges.sort_by_key(|r| r.0);
    (!ranges.is_empty()).then_some(ranges)
}

/// PCI vendor id of `device`'s adapter.
fn vendor(device: &ID3D12Device) -> Option<u32> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
        let adapter: IDXGIAdapter = factory.EnumAdapterByLuid(device.GetAdapterLuid()).ok()?;
        Some(adapter.GetDesc().ok()?.VendorId)
    }
}

/// The written pages of `[base, base + size)` that hold anything but zeros, with their bytes.
unsafe fn written_pages(base: usize, size: usize) -> Result<Vec<(usize, Vec<u8>)>, String> {
    let mut out = Vec::new();
    let mut buf: Vec<*mut c_void> = vec![std::ptr::null_mut(); 1 << 16];
    let end = base + size;
    let mut at = base;
    while at < end {
        let (mut n, mut page) = (buf.len(), 0u32);
        let status = GetWriteWatch(0, at as *const c_void, end - at, buf.as_mut_ptr(), &mut n, &mut page);
        if status != 0 {
            return Err(format!("GetWriteWatch at {at:#x} failed ({status})"));
        }
        for &p in &buf[..n] {
            let s = std::slice::from_raw_parts(p as *const u8, page as usize);
            if s.iter().any(|&b| b != 0) {
                out.push((p as usize, s.to_vec()));
            }
        }
        if n < buf.len() {
            break;
        }
        at = buf[n - 1] as usize + page as usize;
    }
    Ok(out)
}

/// Reserves every free stretch the window's `len` fits in (1 GiB or more for a larger window; but
/// its first 256 MiB, or less than half the window, room for the driver's own small mappings)
/// outside `[hole, hole + len)`. A window under 1 GiB (512 MB with the 16-window layout) found a
/// stretch between its size and 1 GiB unreserved, and the driver mapped its heap there.
unsafe fn groom(hole: usize, len: usize) -> Vec<usize> {
    groom_with(hole, len, len.min(1 << 30), (256usize << 20).min(len / 2) & !0xFFFF)
}

/// `groom` for stretches of `min_region` or more, leaving `headroom` at the start of each.
unsafe fn groom_with(hole: usize, len: usize, min_region: usize, headroom: usize) -> Vec<usize> {
    let (top, mut a, mut got) = (0x7FFF_FFFE_0000usize, 0x1_0000usize, Vec::new());
    while a < top {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(a as *const c_void, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
            break;
        }
        let (base, end) = (m.BaseAddress as usize, (m.BaseAddress as usize + m.RegionSize).min(top));
        a = end;
        if m.State != MEM_FREE || m.RegionSize < min_region {
            continue;
        }
        let s = ((base + 0xFFFF) & !0xFFFF).saturating_add(headroom);
        for (s, e) in [(s, end.min(hole)), (s.max(hole + len), end)] {
            let mut s = s;
            while s < e {
                let n = (e - s).min(1 << 40);
                let p = VirtualAlloc(s as *const c_void, n, MEM_RESERVE, PAGE_NOACCESS);
                if !p.is_null() {
                    got.push(p as usize);
                }
                s += n;
            }
        }
    }
    got
}

unsafe fn ungroom(got: Vec<usize>) {
    for p in got {
        VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
    }
}

/// Window `[base, base + size)` (a whole `VirtualAlloc` allocation of its own) remade as a driver
/// heap mapped at `base`, its pages as they were and write-watched: the heap and a buffer over all
/// of it, mapped for good. On failure the window is the title's memory again, its pages as they
/// were.
pub(super) unsafe fn remake(device: &ID3D12Device, base: usize, size: usize) -> Result<(ID3D12Heap, ID3D12Resource), String> {
    remake_with_after_release(device, base, size, || Ok(()))
}

unsafe fn remake_with_after_release(
    device: &ID3D12Device,
    base: usize,
    size: usize,
    after_release: impl FnOnce() -> Result<(), String>,
) -> Result<(ID3D12Heap, ID3D12Resource), String> {
    let t0 = std::time::Instant::now();
    let pages = written_pages(base, size)?;
    let kept: usize = pages.iter().map(|p| p.1.len()).sum();
    if VirtualFree(base as *mut c_void, 0, MEM_RELEASE) == 0 {
        return Err(format!("VirtualFree of the window at {base:#x} failed"));
    }
    let restore = |why: String| -> String {
        let p = VirtualAlloc(base as *const c_void, size, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE);
        if p as usize != base {
            let os_error = windows_sys::Win32::Foundation::GetLastError();
            crate::xlog_error!(
                "D3D12.X: coherent window could not be restored at {base:#x} ({size} bytes, got {p:?}, Windows error {os_error}) after {why}; stopping before guest memory is used"
            );
            crate::log::flush();
            windows_sys::Win32::System::Threading::TerminateProcess(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                0x7C1_0003,
            );
            std::process::abort();
        }
        for (a, bytes) in &pages {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), *a as *mut u8, bytes.len());
        }
        why
    };
    let groomed = groom(base, size);
    let reservations = groomed.len();
    let made = (|| -> Result<(ID3D12Heap, ID3D12Resource, usize), String> {
        after_release()?;
        let properties = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        // write-watched as the title's own window was: its CPU writes to textures there are found so
        let flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH;
        let desc = D3D12_HEAP_DESC { SizeInBytes: size as u64, Properties: properties, Alignment: 0x1_0000, Flags: flags };
        let mut heap: Option<ID3D12Heap> = None;
        super::title_textures::own_work(|| device.CreateHeap(&desc, &mut heap)).map_err(|e| format!("CreateHeap (write-watched): {e}"))?;
        let heap = heap.ok_or("CreateHeap")?;
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buf: Option<ID3D12Resource> = None;
        device.CreatePlacedResource(&heap, 0, &buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buf).map_err(|e| format!("CreatePlacedResource: {e}"))?;
        let buf = buf.ok_or("CreatePlacedResource")?;
        let mut p: *mut c_void = std::ptr::null_mut();
        buf.Map(0, Some(&D3D12_RANGE::default()), Some(&mut p)).map_err(|e| format!("Map: {e}"))?;
        Ok((heap, buf, p as usize))
    })();
    ungroom(groomed);
    // (`GetWriteWatch` reads the mapping: the window can stay in `Uma::watch_regions`)
    let watched = || {
        let (mut one, mut n, mut page) = ([std::ptr::null_mut::<c_void>(); 1], 1usize, 0u32);
        GetWriteWatch(0, base as *const c_void, size, one.as_mut_ptr(), &mut n, &mut page) == 0
    };
    match made {
        Ok((heap, buf, p)) if p == base && watched() => {
            if crate::hle::kernelx::window_use::measuring() {
                // (the driver's mapping starts with every page as written)
                let left = ResetWriteWatch(base as *const c_void, size);
                crate::xlog_info!("D3D12.X: the write watch of the window at {base:#x} begins anew ({left}) for the zero scan");
            }
            for (a, bytes) in &pages {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), *a as *mut u8, bytes.len());
            }
            super::residency_priority::set_heap(device, &heap, super::residency_priority::ResidencyTier::High);
            crate::xlog_info!(
                "D3D12.X: the coherent window at {base:#x} ({} MB) is a driver CUSTOM write-back L0 heap mapped at its address, write-watched ({reservations} reservations, {} pages kept, {} KB, {} ms)",
                size >> 20,
                pages.len(),
                kept >> 10,
                t0.elapsed().as_millis()
            );
            Ok((heap, buf))
        }
        Ok((heap, buf, p)) => {
            buf.Unmap(0, None);
            drop((buf, heap));
            Err(restore(if p == base {
                "GetWriteWatch cannot read the heap's mapping".to_string()
            } else {
                format!("Map gave {p:#x}, not the window's {base:#x} ({reservations} reservations)")
            }))
        }
        Err(e) => Err(restore(e)),
    }
}

/// A coherent window remade as driver heap(s): the buffer shaders bind, the heaps `(offset, len,
/// heap)` that resources placed in the window go to, and the write-watched parts `(va, len)` when
/// they are not the whole window (a mixed window's CUSTOM segments).
pub(super) struct Remade {
    pub buf_raw: usize,
    pub gpu_va: u64,
    pub heaps: Vec<(usize, usize, usize)>,
    pub watched_regions: Option<Vec<(usize, usize)>>,
}

/// `remake`, or `remake_mixed` with `UCL_UMA_DRIVER=mixed:...` when `first` (the ranges are those
/// of the first coherent window; a 16-window layout's further ones are one CUSTOM heap each).
pub(super) unsafe fn remake_window(device: &ID3D12Device, base: usize, size: usize, first: bool) -> Result<Remade, String> {
    if let Some(ranges) = mixed_ranges().filter(|_| first) {
        if gpu_upload_heaps_inner(device) {
            return remake_mixed(device, base, size, &ranges);
        }
        crate::xlog_warn!("D3D12.X: UCL_UMA_DRIVER=mixed: the adapter has no GPU_UPLOAD heaps (Resizable BAR off?), so the coherent window is one CUSTOM heap");
    }
    let (heap, buf) = remake(device, base, size)?;
    let gpu_va = buf.GetGPUVirtualAddress();
    Ok(Remade { buf_raw: buf.into_raw() as usize, gpu_va, heaps: vec![(0, size, heap.into_raw() as usize)], watched_regions: None })
}

/// Whether the adapter makes `GPU_UPLOAD` heaps (`D3D12_OPTIONS16`; needs Resizable BAR). Asked
/// before the window is released: a segment's mapping stays with the driver after its heap is
/// dropped, so a window cannot be made whole again once a segment has been mapped.
#[cfg(test)]
pub(super) unsafe fn gpu_upload_heaps(device: &ID3D12Device) -> bool {
    gpu_upload_heaps_inner(device)
}

unsafe fn gpu_upload_heaps_inner(device: &ID3D12Device) -> bool {
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    device
        .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, &mut opts as *mut _ as *mut c_void, std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>() as u32)
        .is_ok()
        && opts.GPUUploadHeapSupported.as_bool()
}

#[cfg(test)]
thread_local! {
    /// tests: `mapped_segment` refuses `GPU_UPLOAD` heaps on this thread
    static REFUSE_GPU_UPLOAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn heap_props(upload: bool) -> D3D12_HEAP_PROPERTIES {
    if upload {
        D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() }
    } else {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        }
    }
}

fn buffer_desc(size: usize) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

/// `UCL_UMA_UPLOAD_PRIORITY=1` (read once): the `GPU_UPLOAD` segments of a mixed window get
/// `D3D12_RESIDENCY_PRIORITY_MAXIMUM`, so Windows demotes other heaps first when the process is
/// over its video memory budget.
fn upload_priority_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_UMA_UPLOAD_PRIORITY").is_ok_and(|v| v.trim() == "1"))
}

/// One segment of a mixed window: a heap of `size` bytes (write-watched when `watch`), a buffer
/// over all of it and where the driver mapped it for the CPU.
unsafe fn mapped_segment(device: &ID3D12Device, size: usize, upload: bool, watch: bool) -> Result<(ID3D12Heap, ID3D12Resource, usize), String> {
    #[cfg(test)]
    if upload && REFUSE_GPU_UPLOAD.with(|r| r.get()) {
        return Err("CreateHeap: refused by the test".into());
    }
    let flags = if watch { D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH } else { D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS };
    let desc = D3D12_HEAP_DESC { SizeInBytes: size as u64, Properties: heap_props(upload), Alignment: 0x1_0000, Flags: flags };
    let mut heap: Option<ID3D12Heap> = None;
    super::title_textures::own_work(|| device.CreateHeap(&desc, &mut heap)).map_err(|e| format!("CreateHeap{}: {e}", if watch { " (write-watched)" } else { "" }))?;
    let heap = heap.ok_or("CreateHeap")?;
    if upload && upload_priority_wanted() {
        // (a process over its video memory budget has heaps demoted to system memory: not this one,
        // which every console program reads its buffers from)
        let prio = super::residency_priority::ResidencyTier::Maximum.to_d3d12();
        let set = device.cast::<ID3D12Device1>().and_then(|d| {
            let obj: ID3D12Pageable = heap.cast()?;
            d.SetResidencyPriority(1, &Some(obj), &prio)
        });
        match set {
            Ok(()) => crate::xlog_info!("D3D12.X: UCL_UMA_UPLOAD_PRIORITY: the {} MB GPU_UPLOAD segment has the highest residency priority", size >> 20),
            Err(e) => crate::xlog_warn!("D3D12.X: UCL_UMA_UPLOAD_PRIORITY: SetResidencyPriority: {e}"),
        }
    } else {
        super::residency_priority::set_heap(device, &heap, super::residency_priority::ResidencyTier::High);
    }
    let mut buf: Option<ID3D12Resource> = None;
    device.CreatePlacedResource(&heap, 0, &buffer_desc(size), D3D12_RESOURCE_STATE_COMMON, None, &mut buf).map_err(|e| format!("CreatePlacedResource: {e}"))?;
    let buf = buf.ok_or("CreatePlacedResource")?;
    let mut p: *mut c_void = std::ptr::null_mut();
    buf.Map(0, Some(&D3D12_RANGE::default()), Some(&mut p)).map_err(|e| format!("Map: {e}"))?;
    Ok((heap, buf, p as usize))
}

/// `[0, size)` as contiguous `(offset, len, upload)` segments: `vram_ranges` (sorted) on 64 KiB
/// tiles as `GPU_UPLOAD` segments, the rest CUSTOM.
fn build_segments(size: usize, vram_ranges: &[(usize, usize)]) -> Result<Vec<(usize, usize, bool)>, String> {
    let mut segs = Vec::new();
    let mut cur = 0usize;
    for &(start, len) in vram_ranges {
        let s = start.min(size) & !(TILE - 1);
        let e = start.saturating_add(len).min(size) & !(TILE - 1);
        if e <= s {
            continue;
        }
        if s < cur {
            return Err(format!("overlapping mixed ranges at {s:#x} < {cur:#x}"));
        }
        if s > cur {
            segs.push((cur, s - cur, false));
        }
        segs.push((s, e - s, true));
        cur = e;
    }
    if cur < size {
        segs.push((cur, size - cur, false));
    }
    if !segs.iter().any(|s| s.2) {
        return Err("no GPU_UPLOAD range inside the window".into());
    }
    Ok(segs)
}

/// The window could not be made again at its address after it was released: the title's memory
/// there is gone, so the process stops before guest code uses it (as `remake` does).
unsafe fn stop_unbacked(base: usize, size: usize, got: *mut c_void, why: &str) -> ! {
    let os_error = windows_sys::Win32::Foundation::GetLastError();
    crate::xlog_error!(
        "D3D12.X: coherent window could not be restored at {base:#x} ({size} bytes, got {got:?}, Windows error {os_error}) after {why}; stopping before guest memory is used"
    );
    crate::log::flush();
    windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), 0x7C1_0003);
    std::process::abort();
}

/// `remake` with `UCL_UMA_DRIVER=mixed:...`: the window as one driver heap per segment
/// (`build_segments`), each mapped for the CPU at its place in the window, and one reserved buffer
/// over the window whose tiles map to the segments' heaps. The CUSTOM segments are write-watched
/// (a segment that refuses it fails the remake); the `GPU_UPLOAD` ones are not, and are read
/// through `read_vram_bytes`. On failure the window is the title's memory again, its pages as they
/// were.
pub(super) unsafe fn remake_mixed(device: &ID3D12Device, base: usize, size: usize, vram_ranges: &[(usize, usize)]) -> Result<Remade, String> {
    let t0 = std::time::Instant::now();
    let spec = build_segments(size, vram_ranges)?;
    let min_seg = spec.iter().map(|s| s.1).min().unwrap_or(64 << 20);
    let pages = written_pages(base, size)?;
    let kept: usize = pages.iter().map(|p| p.1.len()).sum();
    if VirtualFree(base as *mut c_void, 0, MEM_RELEASE) == 0 {
        return Err(format!("VirtualFree of the window at {base:#x} failed"));
    }
    let restore = |why: String, placed: Vec<(usize, usize, bool, ID3D12Heap, ID3D12Resource)>, placeholders: Vec<usize>| -> String {
        for (_, _, _, h, b) in placed {
            b.Unmap(0, None);
            drop((b, h));
        }
        for p in placeholders {
            if p != 0 {
                VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
            }
        }
        let p = VirtualAlloc(base as *const c_void, size, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE);
        if p as usize != base {
            stop_unbacked(base, size, p, &why);
        }
        for (a, bytes) in &pages {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), *a as *mut u8, bytes.len());
        }
        why
    };

    // every segment's place reserved on its own, so one segment's mapping cannot land in another's
    let mut placeholders: Vec<usize> = Vec::with_capacity(spec.len());
    for &(off, len, _) in &spec {
        let want = base + off;
        let p = VirtualAlloc(want as *const c_void, len, MEM_RESERVE, PAGE_NOACCESS);
        if p as usize != want {
            if !p.is_null() {
                VirtualFree(p, 0, MEM_RELEASE);
            }
            return Err(restore(format!("placeholder reserve at {want:#x} ({} MB) got {p:?}", len >> 20), Vec::new(), placeholders));
        }
        placeholders.push(want);
    }

    // every free stretch of `min_seg` or more outside the window reserved, but 16 MiB at its start
    // for the driver's own small mappings
    let groomed = groom_with(base, size, min_seg, (16 << 20).min(min_seg / 4));
    let reservations = groomed.len();
    let readable = |at: usize, len: usize| {
        let (mut one, mut n, mut page) = ([std::ptr::null_mut::<c_void>(); 1], 1usize, 0u32);
        GetWriteWatch(0, at as *const c_void, len, one.as_mut_ptr(), &mut n, &mut page) == 0
    };
    let mut placed: Vec<(usize, usize, bool, ID3D12Heap, ID3D12Resource)> = Vec::with_capacity(spec.len());
    let mut fail: Option<String> = None;
    for (idx, &(off, len, upload)) in spec.iter().enumerate() {
        let want = base + off;
        let ph = std::mem::replace(&mut placeholders[idx], 0);
        if VirtualFree(ph as *mut c_void, 0, MEM_RELEASE) == 0 {
            fail = Some(format!("VirtualFree of the placeholder at {want:#x} failed"));
            break;
        }
        // (no write watch on GPU_UPLOAD: its write-combined pages refuse the watch trap's
        // read-only protection, which then retried tens of thousands of times)
        let mut made = mapped_segment(device, len, upload, !upload);
        let mut upload = upload;
        if upload && !matches!(&made, Ok((_, _, p)) if *p == want) {
            // a refused GPU_UPLOAD segment becomes a CUSTOM one: the segments mapped so far cannot
            // be given back (their mappings stay with the driver), so the window is kept whole
            let why = match &made {
                Ok((_, _, p)) => format!("Map gave {p:#x}"),
                Err(e) => e.clone(),
            };
            if let Ok((heap, buf, _)) = std::mem::replace(&mut made, Err(String::new())) {
                buf.Unmap(0, None);
                drop((buf, heap));
            }
            crate::xlog_warn!("D3D12.X: UCL_UMA_DRIVER=mixed: segment {idx} ({} MB GPU_UPLOAD): {why}; it is a CUSTOM write-watched heap instead", len >> 20);
            upload = false;
            made = mapped_segment(device, len, false, true);
        }
        let what = if upload { "GPU_UPLOAD" } else { "CUSTOM" };
        match made {
            Ok((heap, buf, p)) if p == want && (upload || readable(want, len)) => placed.push((off, len, upload, heap, buf)),
            Ok((heap, buf, p)) => {
                buf.Unmap(0, None);
                drop((buf, heap));
                fail = Some(if p == want {
                    format!("segment {idx} ({} MB {what}): GetWriteWatch cannot read its mapping", len >> 20)
                } else {
                    format!("segment {idx} ({} MB {what}): Map gave {p:#x}, wanted {want:#x}", len >> 20)
                });
                break;
            }
            Err(e) => {
                fail = Some(format!("segment {idx} ({} MB {what}): {e}", len >> 20));
                break;
            }
        }
    }
    ungroom(groomed);
    if let Some(why) = fail {
        return Err(restore(why, placed, placeholders));
    }

    // one reserved buffer over the window, its 64 KiB tiles mapped onto the segments' heaps
    let reserved = (|| -> Result<ID3D12Resource, String> {
        let mut res: Option<ID3D12Resource> = None;
        device.CreateReservedResource(&buffer_desc(size), D3D12_RESOURCE_STATE_COMMON, None, &mut res).map_err(|e| format!("CreateReservedResource: {e}"))?;
        let res = res.ok_or("CreateReservedResource")?;
        let queue: ID3D12CommandQueue = super::title_textures::own_work(|| {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
        })
        .map_err(|e| format!("CreateCommandQueue: {e}"))?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| format!("CreateFence: {e}"))?;
        for (off, len, _, heap, _) in &placed {
            let count = (*len / TILE) as u32;
            let coord = D3D12_TILED_RESOURCE_COORDINATE { X: (*off / TILE) as u32, ..Default::default() };
            let region = D3D12_TILE_REGION_SIZE { NumTiles: count, UseBox: false.into(), ..Default::default() };
            let flag = D3D12_TILE_RANGE_FLAG_NONE;
            super::real::send_tile_mapping(&queue, || queue.UpdateTileMappings(&res, 1, Some(&coord), Some(&region), heap, 1, Some(&flag), Some(&0u32), Some(&count), D3D12_TILE_MAPPING_FLAG_NONE));
        }
        queue.Signal(&fence, 1).map_err(|e| format!("Signal: {e}"))?;
        crate::gpu::fence::wait(&fence, 1, device, None, 2000).map_err(|e| format!("tile mapping wait: {e}"))?;
        Ok(res)
    })();
    let res = match reserved {
        Ok(r) => r,
        Err(why) => return Err(restore(why, placed, placeholders)),
    };

    for (a, bytes) in &pages {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), *a as *mut u8, bytes.len());
    }
    let mut parts = Vec::with_capacity(placed.len());
    let mut heaps = Vec::with_capacity(placed.len());
    let mut watched = Vec::new();
    let heaps_upload: Vec<(usize, usize)> = placed.iter().filter(|p| p.2).map(|p| (p.0, p.1)).collect();
    for (off, len, upload, heap, placed_buf) in placed {
        parts.push(format!("{off:#x}+{}MB {}", len >> 20, if upload { "GPU_UPLOAD" } else { "CUSTOM, write-watched" }));
        if !upload {
            watched.push((base + off, len));
        }
        heaps.push((off, len, heap.into_raw() as usize));
        // the segment's CPU mapping lives as long as its buffer: kept for the process
        std::mem::forget(placed_buf);
    }
    crate::xlog_info!(
        "D3D12.X: the coherent window at {base:#x} ({} MB) is mixed driver heaps mapped at its address [{}] ({reservations} reservations, {} pages kept, {} KB, {} ms)",
        size >> 20,
        parts.join(", "),
        pages.len(),
        kept >> 10,
        t0.elapsed().as_millis()
    );
    let vram: Vec<(usize, usize)> = heaps_upload.iter().map(|&(off, len)| (base + off, base + off + len)).collect();
    if !vram.is_empty() {
        init_vram_reader(device, base, size, &res, vram);
    }
    let gpu_va = res.GetGPUVirtualAddress();
    Ok(Remade { buf_raw: res.into_raw() as usize, gpu_va, heaps, watched_regions: Some(watched) })
}

static VRAM_READER_ACTIVE: AtomicBool = AtomicBool::new(false);
static VRAM_READER: Mutex<Option<VramReader>> = Mutex::new(None);

/// Reads the `GPU_UPLOAD` segments of a mixed window by a copy on the GPU into a readback buffer.
struct VramReader {
    window_base: usize,
    window_end: usize,
    vram_ranges: Vec<(usize, usize)>,
    device: ID3D12Device,
    src_buf: ID3D12Resource,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    fence_val: u64,
    readback: ID3D12Resource,
    readback_ptr: *mut u8,
    readback_cap: usize,
}

unsafe impl Send for VramReader {}

impl Drop for VramReader {
    fn drop(&mut self) {
        super::submit_markers::forget_list(self.list.as_raw());
    }
}

pub(super) unsafe fn make_readback(device: &ID3D12Device, cap: usize) -> Result<(ID3D12Resource, *mut u8), String> {
    let mut rb: Option<ID3D12Resource> = None;
    let desc = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..buffer_desc(cap) };
    device
        .CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut rb,
        )
        .map_err(|e| format!("readback CreateCommittedResource({cap}): {e}"))?;
    let rb = rb.ok_or("readback")?;
    let mut p: *mut c_void = std::ptr::null_mut();
    rb.Map(0, None, Some(&mut p)).map_err(|e| format!("readback Map: {e}"))?;
    Ok((rb, p as *mut u8))
}

unsafe fn init_vram_reader(device: &ID3D12Device, window_base: usize, window_size: usize, src_buf: &ID3D12Resource, vram_ranges: Vec<(usize, usize)>) {
    let made = (|| -> Result<VramReader, String> {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
            .map_err(|e| format!("copy queue: {e}"))?;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).map_err(|e| format!("copy allocator: {e}"))?;
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None).map_err(|e| format!("copy list: {e}"))?;
        list.Close().map_err(|e| format!("copy list Close: {e}"))?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| format!("copy fence: {e}"))?;
        let cap = 32 << 20;
        let (readback, readback_ptr) = make_readback(device, cap)?;
        Ok(VramReader {
            window_base,
            window_end: window_base + window_size,
            vram_ranges,
            device: device.clone(),
            src_buf: src_buf.clone(),
            queue,
            alloc,
            list,
            fence,
            fence_val: 0,
            readback,
            readback_ptr,
            readback_cap: cap,
        })
    })();
    match made {
        Ok(r) => {
            *VRAM_READER.lock().unwrap() = Some(r);
            VRAM_READER_ACTIVE.store(true, Ordering::Release);
        }
        Err(e) => crate::xlog_warn!("D3D12.X: no GPU reader for the mixed window's GPU_UPLOAD segments ({e}): they are read through the BAR"),
    }
}

/// `[at, at + len)` read by a copy on the GPU (`CopyBufferRegion` to a readback buffer) where it
/// overlaps a `GPU_UPLOAD` segment of a mixed window: CPU reads of that video memory through the
/// BAR ran at 12-84 MiB/s. None where it does not.
pub(super) unsafe fn read_vram_bytes(at: usize, len: usize) -> Option<Vec<u8>> {
    if len == 0 || !VRAM_READER_ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let mut g = VRAM_READER.lock().unwrap();
    let r = g.as_mut()?;
    let end = at.checked_add(len)?;
    if at < r.window_base || end > r.window_end || !r.vram_ranges.iter().any(|&(s, e)| at < e && end > s) {
        return None;
    }
    if len > r.readback_cap {
        let cap = len.next_power_of_two().max(32 << 20);
        let (rb, ptr) = make_readback(&r.device, cap).ok()?;
        r.readback.Unmap(0, None);
        r.readback = rb;
        r.readback_ptr = ptr;
        r.readback_cap = cap;
    }
    r.alloc.Reset().ok()?;
    super::submit_markers::reset_ucl_list(&r.device, &r.list, &r.alloc, "uma-reader").ok()?;
    r.list.CopyBufferRegion(&r.readback, 0, &r.src_buf, (at - r.window_base) as u64, len as u64);
    super::submit_markers::close_ucl_list(&r.list, super::submit_markers::OpKind::Copy).ok()?;
    let cl: ID3D12CommandList = r.list.cast().ok()?;
    r.queue.ExecuteCommandLists(&[Some(cl)]);
    r.fence_val += 1;
    r.queue.Signal(&r.fence, r.fence_val).ok()?;
    crate::gpu::fence::wait(&r.fence, r.fence_val, &r.device, None, 5000).ok()?;
    let mut out = vec![0u8; len];
    std::ptr::copy_nonoverlapping(r.readback_ptr, out.as_mut_ptr(), len);
    Some(out)
}

/// Number of 256 MiB slices covering a 4 GiB coherent UMA window for hot-slice telemetry.
const COHERENT_SLICES: usize = 16;
const COHERENT_SLICE_SHIFT: usize = 28; // 256 MiB per slice
static COHERENT_SLICE_TOUCHES: [AtomicU64; COHERENT_SLICES] = [const { AtomicU64::new(0) }; COHERENT_SLICES];
static COHERENT_WIN_INDEX: AtomicUsize = AtomicUsize::new(usize::MAX);
static COHERENT_WIN_MB: AtomicUsize = AtomicUsize::new(0);

/// Record write-watch dirty pages touching the coherent UMA window (`[win_base, win_base + win_size)`)
/// into lock-free 256 MiB slice buckets (`dirty` must be sorted ascending).
/// Runs in O(log N + K) with one atomic `fetch_add` per touched 256 MiB slice per look.
pub(super) fn note_coherent_dirty_pages(win_idx: usize, win_base: usize, win_size: usize, dirty: &[usize]) {
    if win_size == 0 || dirty.is_empty() {
        return;
    }
    let Some(win_end) = win_base.checked_add(win_size) else { return };
    let start = dirty.partition_point(|&a| a < win_base);
    if start >= dirty.len() || dirty[start] >= win_end {
        return;
    }
    let win_mb = win_size >> 20;
    if COHERENT_WIN_INDEX.load(Ordering::Relaxed) != win_idx {
        COHERENT_WIN_INDEX.store(win_idx, Ordering::Relaxed);
    }
    if COHERENT_WIN_MB.load(Ordering::Relaxed) != win_mb {
        COHERENT_WIN_MB.store(win_mb, Ordering::Relaxed);
    }
    let mut cur_slice = usize::MAX;
    let mut cur_count = 0u64;
    for &addr in &dirty[start..] {
        if addr >= win_end {
            break;
        }
        let slice = ((addr - win_base) >> COHERENT_SLICE_SHIFT).min(COHERENT_SLICES - 1);
        if slice != cur_slice {
            if cur_count > 0 && cur_slice < COHERENT_SLICES {
                COHERENT_SLICE_TOUCHES[cur_slice].fetch_add(cur_count, Ordering::Relaxed);
            }
            cur_slice = slice;
            cur_count = 1;
        } else {
            cur_count += 1;
        }
    }
    if cur_count > 0 && cur_slice < COHERENT_SLICES {
        COHERENT_SLICE_TOUCHES[cur_slice].fetch_add(cur_count, Ordering::Relaxed);
    }
}

/// Format a periodic hot-slice telemetry line from `counts` (16 × 256 MiB slices), highlighting
/// the hottest slices and the contiguous 512 MiB pair for `UCL_UMA_DRIVER=mixed`.
pub(super) fn format_coherent_hot_slices_line(
    win_idx: usize,
    win_mb: usize,
    counts: &[u64; COHERENT_SLICES],
) -> Option<String> {
    let total: u64 = counts.iter().copied().sum();
    if total == 0 {
        return None;
    }
    let mut ranked: Vec<(usize, u64)> = counts
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, c)| c > 0)
        .collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top: Vec<String> = ranked
        .iter()
        .take(6)
        .map(|&(s, c)| {
            let start_mb = s * 256;
            let end_mb = (start_mb + 256).min(win_mb.max(start_mb + 256));
            let pct = c as f64 * 100.0 / total as f64;
            format!("s{s}[{start_mb}..{end_mb}MB]={pct:.1}%({c})")
        })
        .collect();
    let best_512 = (0..COHERENT_SLICES - 1)
        .max_by_key(|&s| counts[s].saturating_add(counts[s + 1]))
        .unwrap_or(0);
    let pair_sum = counts[best_512].saturating_add(counts[best_512 + 1]);
    let pair_pct = pair_sum as f64 * 100.0 / total as f64;
    Some(format!(
        "coherent window {win_idx} ({win_mb} MB) hot slices (256 MiB, {total} dirty pages): {}; hottest 512 MiB mixed:{}:512 ({pair_pct:.1}%)",
        top.join(", "),
        best_512 * 256,
    ))
}

/// Take and reset the coherent window hot-slice counters for periodic (~60 s) logging.
pub(crate) fn coherent_hot_slices_status_line() -> Option<String> {
    let win_idx = COHERENT_WIN_INDEX.load(Ordering::Relaxed);
    if win_idx == usize::MAX {
        return None;
    }
    let win_mb = COHERENT_WIN_MB.load(Ordering::Relaxed);
    let counts: [u64; COHERENT_SLICES] =
        std::array::from_fn(|i| COHERENT_SLICE_TOUCHES[i].swap(0, Ordering::Relaxed));
    format_coherent_hot_slices_line(win_idx, win_mb, &counts)
}

#[cfg(test)]
mod tests;

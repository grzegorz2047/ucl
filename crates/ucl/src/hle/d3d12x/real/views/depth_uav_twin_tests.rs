#![cfg(feature = "t-d3d12x-real")]
use super::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Runs the test `name` of this module again in a child process with `UCL_DEPTH_UAV_TWIN=1`
/// and unified memory (the shared heap and the switch are the process's). True: this is the
/// child, which does the work.
fn in_child(name: &str) -> bool {
    const CHILD: &str = "UCL_TEST_DEPTH_UAV_TWIN_CHILD";
    if std::env::var_os(CHILD).is_some() {
        return true;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &format!("hle::d3d12x::real::views::depth_uav_twin_tests::{name}"), "--nocapture"])
        .env(CHILD, "1")
        .env("UCL_DEPTH_UAV_TWIN", "1")
        .env("UCL_UMA_MB", "64")
        .env("UCL_COHERENT_MB", "64")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    print!("{}", String::from_utf8_lossy(&output.stdout));
    // a skip in the child is a skip of this test: its line goes where the suite's skips go
    use std::io::Write;
    for l in String::from_utf8_lossy(&output.stderr).lines().filter(|l| l.starts_with("SKIPPED")) {
        let _ = writeln!(std::io::stderr(), "{l}");
    }
    false
}

/// An adopted WARP device with a DIRECT queue, allocator and list of the PC's, a DSV heap of
/// the PC's, a console view heap of 4 slots (in the shared heap), and a 16x16 console
/// D24_UNORM_S8_UINT with ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS made through
/// CreateCommittedResource, with a DSV. None: skipped.
struct Fixture {
    dev: ID3D12Device,
    queue: ID3D12CommandQueue,
    _alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    dsv_heap: ID3D12DescriptorHeap,
    dsv: u64,
    heap: ID3D12DescriptorHeap,
    base: u64,
    depth: ID3D12Resource,
}

impl Fixture {
    unsafe fn new() -> Option<Fixture> {
        use super::super::super::{console_heap, depth_uav};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        if crate::gpu::uma::get().is_none() {
            crate::gpu::recomp::runner::skip_test("no unified memory");
            return None;
        }
        let mut debug_iface: Option<ID3D12Debug> = None;
    if D3D12GetDebugInterface(&mut debug_iface).is_ok() {
        if let Some(dbg) = debug_iface {
            dbg.EnableDebugLayer();
        }
    }
    let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
            crate::gpu::recomp::runner::skip_test("no WARP device");
            return None;
        };
        let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
            crate::gpu::recomp::runner::skip_test("no WARP device");
            return None;
        };
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::skip_test("no WARP device");
            return None;
        }
        let dev = dev.unwrap();
        // the DSV heap and the list are the PC's; then the device as a title's
        let dsv_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 1, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 })
            .unwrap();
        let dsv = dsv_heap.GetCPUDescriptorHandleForHeapStart().ptr as u64;
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let d = dev.as_raw();
        adopt(d, Kind::Device);

        // a console view heap of 4 slots (in the shared heap)
        let mut heap_raw = std::ptr::null_mut();
        let hr = dev_create_descriptor_heap_x(d, &[0, 4, 1, 0],&ID3D12DescriptorHeap::IID as *const _ as *const GUID, &mut heap_raw);
        assert!(hr >= 0 && !heap_raw.is_null(), "console view heap: {hr:#x}");
        let heap = ID3D12DescriptorHeap::from_raw(heap_raw);
        let base = console_heap::start(heap_raw as usize).expect("console heap start");

        let console = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_D24_UNORM_S8_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut raw = std::ptr::null_mut();
        let hr = dev_create_committed_resource_x(
            d,
            &props as *const _ as usize,
            0,
            &console as *const _ as usize,
            D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as usize,
            0,
            &ID3D12Resource::IID as *const _ as *const GUID,
            &mut raw,
        );
        assert!(hr >= 0 && !raw.is_null(), "the depth buffer: {hr:#x}");
        let depth = ID3D12Resource::from_raw(raw);
        assert!(depth_uav::kept(raw as usize), "the buffer is kept");

        dev_create_dsv_x(
            d,
            raw,
            &D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT_D24_UNORM_S8_UINT, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, ..Default::default() },
            dsv,
        );
        Some(Fixture { dev, queue, _alloc: alloc, list, dsv_heap, dsv, heap, base, depth })
    }
}

fn uav(format: DXGI_FORMAT, plane: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: plane } },
    }
}

/// A stencil UAV of a console depth buffer with unordered access, made through the device
/// calls (`UCL_DEPTH_UAV_TWIN=1`, the shared view heap): the slot's UAV and its companion SRV
/// name the buffer's R8 twin and the T# reads as 8-bit uint; a depth UAV stays a null view
/// with its reason; the DSV is known; the twin goes with the buffer. On WARP, in a child
/// process.
#[test]
fn gpu_a_stencil_uav_of_a_console_depth_buffer_is_a_view_of_its_twin() {
    if !in_child("gpu_a_stencil_uav_of_a_console_depth_buffer_is_a_view_of_its_twin") {
        return;
    }
    use super::super::super::{console_heap, depth_uav};
    unsafe {
        let Some(f) = Fixture::new() else { return };
        let base = f.base;
        let slot_cpu = |k: u64| base + k * console_heap::SLOT as u64;
        let Fixture { dev, dsv_heap, dsv, heap, depth, .. } = f;
        let (d, raw) = (dev.as_raw(), depth.as_raw());
        assert_eq!(depth_uav::dsv_names(dsv as usize), Some(raw as usize), "the DSV is known");

        let (made, alive, redirected, _) = depth_uav::counts();
        dev_create_uav_checked_x(d, raw, std::ptr::null_mut(), &uav(DXGI_FORMAT_X24_TYPELESS_G8_UINT, 1), slot_cpu(0));
        dev_create_uav_checked_x(d, raw, std::ptr::null_mut(), &uav(DXGI_FORMAT_R24_UNORM_X8_TYPELESS, 0), slot_cpu(1));
        // a second stencil UAV takes the same twin
        dev_create_uav_checked_x(d, raw, std::ptr::null_mut(), &uav(DXGI_FORMAT_R8_UINT, 0), slot_cpu(2));
        // an unregistered PC depth buffer (created without UCL's hook) stays a null view with its reason
        let orig_create: unsafe extern "system" fn(
            *mut c_void,
            *const D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_FLAGS,
            *const D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_STATES,
            *const D3D12_CLEAR_VALUE,
            *const GUID,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(orig_fn(d, 27));
        let unreg_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R24G8_TYPELESS,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ..Default::default()
        };
        let mut unreg_raw = std::ptr::null_mut();
        let hr = orig_create(
            d,
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &unreg_desc,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            std::ptr::null(),
            &ID3D12Resource::IID as *const _ as *const GUID,
            &mut unreg_raw,
        );
        assert!(hr >= 0 && !unreg_raw.is_null());
        let unreg = ID3D12Resource::from_raw(unreg_raw);
        dev_create_uav_checked_x(d, unreg_raw, std::ptr::null_mut(), &uav(DXGI_FORMAT_R24_UNORM_X8_TYPELESS, 0), slot_cpu(3));
        let (made2, alive2, redirected2, nulls) = depth_uav::counts();
        assert_eq!((made2 - made, alive2 - alive, redirected2 - redirected), (2, 2, 3), "stencil + depth twins, three views of them");
        assert_eq!(nulls, ["UCL did not see the buffer created"], "the unregistered depth buffer stays a null view, with its reason");

        let twin = depth_uav::twin_of(raw as usize).expect("a stencil twin");
        let t = ID3D12Resource::from_raw_borrowed(&(twin as *mut c_void)).unwrap().GetDesc();
        assert_eq!((t.Format, t.Width, t.Height, t.DepthOrArraySize, t.MipLevels), (DXGI_FORMAT_R8_TYPELESS, 16, 16, 1, 1));
        assert!(t.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0);
        assert_eq!(title_address(twin), None, "the twin is no title memory");
        for k in [0, 2] {
            let s = console_heap::slot(slot_cpu(k)).unwrap();
            assert_ne!(s.shared_srv, 0, "slot {k} is in the shared heap");
            assert_eq!(console_heap::names_of(&s), (twin, twin), "slot {k}: SRV and UAV of the twin");
            let mut w = [0u32; 8];
            std::ptr::copy_nonoverlapping(slot_cpu(k) as *const u32, w.as_mut_ptr(), 8);
            assert_eq!((w[0], (w[1] >> 20) & 0x1FF), (s.index, 5), "slot {k}: the T# of an R8_UINT image");
        }
        let depth_twin = depth_uav::depth_twin_of(raw as usize).expect("a depth twin for D24S8");
        let dt = ID3D12Resource::from_raw_borrowed(&(depth_twin as *mut c_void)).unwrap().GetDesc();
        assert_eq!((dt.Format, dt.Width, dt.Height, dt.DepthOrArraySize, dt.MipLevels), (DXGI_FORMAT_R32_TYPELESS, 16, 16, 1, 1));
        let s = console_heap::slot(slot_cpu(1)).unwrap();
        assert_eq!(console_heap::names_of(&s), (depth_twin, depth_twin), "slot 1: SRV and UAV of the D24S8 depth twin");
        let s3 = console_heap::slot(slot_cpu(3)).unwrap();
        assert_eq!(console_heap::names_of(&s3).1, 0, "the unregistered buffer's view is a null view");

        drop(unreg);
        drop(heap);
        drop(depth);
        assert!(!depth_uav::kept(raw as usize), "the buffer is forgotten at its last release");
        assert_eq!(depth_uav::counts().1, alive, "the twin goes with the buffer's Cell");
        drop(dsv_heap);
    }
}

/// A console depth buffer the title places at an address in unified memory
/// (CreatePlacedResourceX) and a stencil UAV of that memory made by address (device #71, on
/// UCL's own object there): the buffer is kept under its title address with the state it was
/// made in, and the view by address is a view of that buffer's twin. On WARP, in a child
/// process.
#[test]
fn gpu_a_stencil_uav_by_address_is_a_view_of_the_placed_buffers_twin() {
    if !in_child("gpu_a_stencil_uav_by_address_is_a_view_of_the_placed_buffers_twin") {
        return;
    }
    use super::super::super::{console_heap, depth_uav, device_x, vram};
    unsafe {
        let Some(f) = Fixture::new() else { return };
        let d = f.dev.as_raw();
        let Some(va) = crate::gpu::uma::get().and_then(|u| u.alloc(1 << 20, 0x1_0000)) else {
            crate::gpu::recomp::runner::skip_test("no unified memory for the buffer");
            return;
        };
        let va = va as u64;
        let console = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_D24_UNORM_S8_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let rdesc = &console as *const _ as *const u8;
        let mut raw = std::ptr::null_mut();
        let hr = device_x::create_placed_resource_x(
            d,
            va,
            rdesc,
            D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32,
            std::ptr::null(),
            &ID3D12Resource::IID as *const _ as *const GUID,
            &mut raw,
        );
        assert!(hr >= 0 && !raw.is_null(), "the placed depth buffer: {hr:#x}");
        let _placed = ID3D12Resource::from_raw(raw);
        let at = vram::canonical_va(va as usize);
        assert_eq!(depth_uav::made_in(raw as usize), Some((Some(D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32), Some(at))), "kept under its title address, made in DEPTH_WRITE");

        // #71: { the PC's UAV desc; the GPU address @0x28 }
        let mut view = [0u64; 8];
        std::ptr::write_unaligned(view.as_mut_ptr() as *mut D3D12_UNORDERED_ACCESS_VIEW_DESC, uav(DXGI_FORMAT_X24_TYPELESS_G8_UINT, 1));
        view[5] = va;
        dev_create_uav_at_x(d, rdesc, view.as_ptr() as *const u8, f.base);
        let twin = depth_uav::twin_of(raw as usize).expect("the placed buffer has a stencil twin");
        let s = console_heap::slot(f.base).unwrap();
        assert_eq!(console_heap::names_of(&s), (twin, twin), "the view by address names the placed buffer's twin");
        assert_eq!(depth_uav::made_in(raw as usize).unwrap().0, Some(D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32), "the view's own object (made in COMMON) does not change the buffer's state");
    }
}

/// ClearUnorderedAccessViewUint of console code with the console handles of a stencil UAV
/// and the depth buffer as its resource: the PC clear goes to the twin the slot's view names,
/// and the twin reads back the value. On WARP, in a child process.
#[test]
fn gpu_clear_uav_of_a_stencil_uav_clears_the_twin() {
    if !in_child("gpu_clear_uav_of_a_stencil_uav_clears_the_twin") {
        return;
    }
    use super::super::super::{console_heap, depth_uav, list_x};
    unsafe {
        let Some(f) = Fixture::new() else { return };
        let (d, raw) = (f.dev.as_raw(), f.depth.as_raw());
        let slot = f.base;
        dev_create_uav_checked_x(d, raw, std::ptr::null_mut(), &uav(DXGI_FORMAT_X24_TYPELESS_G8_UINT, 1), slot);
        let twin = depth_uav::twin_of(raw as usize).expect("a stencil twin");
        let twin = ID3D12Resource::from_raw_borrowed(&(twin as *mut c_void)).unwrap().clone();

        // the title's call (#53) with the shared heap bound, on a stand-in of the list whose
        // PC ClearUnorderedAccessViewUint (#49) notes the resource it is given and goes on to
        // the list's own: what the PC call gets, not only what UCL counted
        static PC_CLEAR: AtomicUsize = AtomicUsize::new(0);
        static LIST: AtomicUsize = AtomicUsize::new(0);
        static GOT: AtomicUsize = AtomicUsize::new(0);
        type ClearUint = unsafe extern "system" fn(*mut c_void, u64, u64, usize, *const u32, u32, *const c_void);
        unsafe extern "system" fn noting(_this: *mut c_void, gpu: u64, cpu: u64, res: usize, values: *const u32, n: u32, rects: *const c_void) {
            GOT.store(res, Ordering::Relaxed);
            let pc: ClearUint = std::mem::transmute(PC_CLEAR.load(Ordering::Relaxed));
            pc(LIST.load(Ordering::Relaxed) as *mut c_void, gpu, cpu, res, values, n, rects)
        }
        let l = &f.list;
        l.SetDescriptorHeaps(&[console_heap::global_heap()]);
        let lraw = l.as_raw();
        LIST.store(lraw as usize, Ordering::Relaxed);
        PC_CLEAR.store(*(*(lraw as *const *const usize)).add(49), Ordering::Relaxed);
        let mut pc_vt = [0usize; 64];
        pc_vt[49] = noting as usize;
        // (`orig_fn` reads the PC table at -1 of the object's table)
        let ext_vt = [pc_vt.as_ptr() as usize, 0];
        let stand_in = [ext_vt.as_ptr().add(1)];
        let (done, not_done) = depth_uav::clears();
        list_x::clear_uav_uint_x(stand_in.as_ptr() as *mut c_void, slot, slot, raw as usize, [0x5Au32; 4].as_ptr(), 0, std::ptr::null());
        let (done2, not_done2) = depth_uav::clears();
        assert_eq!((done2 - done, not_done2 - not_done), (1, 0), "the clear went to the twin");
        assert_eq!(GOT.load(Ordering::Relaxed), twin.as_raw() as usize, "the PC clear gets the twin as its resource, not the depth buffer");
        // a depth-plane UAV of the D24S8 buffer redirects clears to the depth twin; a null UAV slot is not cleared
        let depth_slot = slot + console_heap::SLOT as u64;
        dev_create_uav_checked_x(d, raw, std::ptr::null_mut(), &uav(DXGI_FORMAT_R32_UINT, 0), depth_slot);
        let depth_twin_raw = depth_uav::depth_twin_of(raw as usize).expect("a D24S8 depth twin");
        GOT.store(0, Ordering::Relaxed);
        list_x::clear_uav_uint_x(stand_in.as_ptr() as *mut c_void, depth_slot, depth_slot, raw as usize, [0x11u32; 4].as_ptr(), 0, std::ptr::null());
        let (done3, not_done3) = depth_uav::clears();
        assert_eq!((done3 - done2, not_done3 - not_done2, GOT.load(Ordering::Relaxed)), (1, 0, depth_twin_raw), "a clear through the D24S8 depth UAV goes to the depth twin");
        let null_slot = slot + 2 * console_heap::SLOT as u64;
        dev_create_uav_checked_x(d, std::ptr::null_mut(), std::ptr::null_mut(), &uav(DXGI_FORMAT_R32_UINT, 0), null_slot);
        GOT.store(0, Ordering::Relaxed);
        list_x::clear_uav_uint_x(stand_in.as_ptr() as *mut c_void, null_slot, null_slot, raw as usize, [0x22u32; 4].as_ptr(), 0, std::ptr::null());
        let (done4, not_done4) = depth_uav::clears();
        assert_eq!((done4 - done3, not_done4 - not_done3, GOT.load(Ordering::Relaxed)), (0, 1, 0), "a clear through a null view is not done");

        // the twin to a readback buffer
        let td = twin.GetDesc();
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        f.dev.GetCopyableFootprints(&td, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total));
        let mut rb: Option<ID3D12Resource> = None;
        f.dev
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: total,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut rb,
            )
            .expect("readback buffer");
        let rb = rb.unwrap();
        let b = [D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(twin.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
        }];
        l.ResourceBarrier(&b);
        for b in b {
            let tr = std::mem::ManuallyDrop::into_inner(b.Anonymous.Transition);
            let _ = std::mem::ManuallyDrop::into_inner(tr.pResource);
        }
        let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&twin), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        l.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        l.Close().expect("close list");
        super::super::super::vram::before_execute(&f.queue);
        f.queue.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
        let fence: ID3D12Fence = f.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        f.queue.Signal(&fence, 1).expect("signal");
        crate::gpu::fence::wait(&fence, 1, &f.dev, None, 5000).expect("the clear and the copy complete");

        let mut p = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).expect("map readback");
        let pitch = fp.Footprint.RowPitch as usize;
        let rows: Vec<Vec<u8>> = (0..16).map(|y| std::slice::from_raw_parts((p as *const u8).add(fp.Offset as usize + y * pitch), 16).to_vec()).collect();
        rb.Unmap(0, None);
        assert!(rows.iter().all(|r| r.iter().all(|&v| v == 0x5A)), "the twin was not cleared: {:x?}", &rows[0]);
    }
}

/// Exhaustive 65,536-value GPU test for console `D16_UNORM_S8_UINT` (format 118 -> PC
/// `R24G8_TYPELESS` 44) depth + stencil UAV twins:
/// 1. Writes all 65,536 `u16` values (`0..=65535`) to the `R16_TYPELESS` depth twin and `0xA5` to
///    the `R8_TYPELESS` stencil twin.
/// 2. Transitions `UNORDERED_ACCESS -> DEPTH_READ` via `list_x::resource_barrier_x`, packing depth
///    into plane 0 (`D24Convert::R16ToD24`) and stencil into plane 1, and verifies `bound_pso` is
///    restored after the internal compute pass.
/// 3. Draws 65,536 hardware points with `SV_Position.z = float(vid) * asfloat(0x37800080)`,
///    `DEPTH_FUNC = EQUAL`, and `STENCIL_FUNC = EQUAL` (`ref = 0xA5`): all 65,536 must pass!
/// 4. Draws 65,536 hardware points with `SV_Position.z = float(vid ^ 1) * asfloat(0x37800080)`:
///    zero may pass (proving strict equality, no tolerance false positives).
/// 5. Clears the DSV to `(depth = 0.5, stencil = 0x3C)`, transitions `DEPTH_WRITE ->
///    UNORDERED_ACCESS`, and verifies plane->twin unpack (`D24ToR16`) reads back `32768` (`u16`)
///    in the depth twin and `0x3C` in the stencil twin.
unsafe fn run_exhaustive_d16s8_depth_uav_test(use_hardware: bool) {
    use super::super::super::{console_heap, depth_uav, list_x};
    use windows::Win32::Graphics::Direct3D::{
        ID3DBlob, D3D_FEATURE_LEVEL_11_0, D3D_PRIMITIVE_TOPOLOGY_POINTLIST,
    };
    use windows::Win32::Graphics::Dxgi::{DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIAdapter1};

    if crate::gpu::uma::get().is_none() {
        crate::gpu::recomp::runner::skip_test("no unified memory");
        return;
    }
    let mut debug_iface: Option<ID3D12Debug> = None;
    if D3D12GetDebugInterface(&mut debug_iface).is_ok() {
        if let Some(dbg) = debug_iface {
            dbg.EnableDebugLayer();
        }
    }
    let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
        crate::gpu::recomp::runner::skip_test("no DXGI factory");
        return;
    };
    let dev: ID3D12Device = if use_hardware {
        let mut chosen = None;
        let mut idx = 0u32;
        while let Ok(adapter) = factory.EnumAdapters1(idx) {
            idx += 1;
            let Ok(desc) = adapter.GetDesc1() else { continue };
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let mut d: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut d).is_ok() {
                chosen = d;
                break;
            }
        }
        let Some(d) = chosen else {
            crate::gpu::recomp::runner::skip_test("no hardware D3D12 adapter");
            return;
        };
        d
    } else {
        let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter1>() else {
            crate::gpu::recomp::runner::skip_test("no WARP device");
            return;
        };
        let mut d: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut d).is_err() {
            crate::gpu::recomp::runner::skip_test("no WARP device");
            return;
        }
        d.unwrap()
    };

    const W: u32 = 256;
    const H: u32 = 256;

    // Create native queue, allocator, list, DSV/RTV heaps, and graphics test PSO before adopting
    // the device/list so internal test setup uses native PC vtables cleanly.
    let queue: ID3D12CommandQueue = dev
        .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
        .unwrap();
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
    let raw_list: ID3D12GraphicsCommandList = dev
        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
        .unwrap();
    let dsv_heap: ID3D12DescriptorHeap = dev
        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            NumDescriptors: 1,
            ..Default::default()
        })
        .unwrap();
    let rtv_heap: ID3D12DescriptorHeap = dev
        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            NumDescriptors: 1,
            ..Default::default()
        })
        .unwrap();

    // Graphics PSO: POINTLIST, DEPTH_FUNC=EQUAL, STENCIL_FUNC=EQUAL, root constant (xor_mask, out_val).
    const VS_HLSL: &str = r#"
cbuffer C : register(b0) { uint xor_mask; uint out_val; };
float4 main(uint vid : SV_VertexID) : SV_Position {
    uint x = vid & 255u;
    uint y = vid >> 8u;
    float nx = (((float)x + 0.5f) / 256.0f) * 2.0f - 1.0f;
    float ny = 1.0f - (((float)y + 0.5f) / 256.0f) * 2.0f;
    uint k = vid ^ xor_mask;
    float z = (float)k * asfloat(0x37800080u);
    return float4(nx, ny, z, 1.0f);
}
"#;
    const PS_HLSL: &str = r#"
cbuffer C : register(b0) { uint xor_mask; uint out_val; };
uint main() : SV_Target0 { return out_val; }
"#;
    let vs_bc = compile(VS_HLSL, "vs_5_0");
    let ps_bc = compile(PS_HLSL, "ps_5_0");
    assert!(!vs_bc.is_empty() && !ps_bc.is_empty(), "test VS/PS compile failed");
    let rs_param = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 2 },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let mut rs_blob: Option<ID3DBlob> = None;
    D3D12SerializeRootSignature(
        &D3D12_ROOT_SIGNATURE_DESC { NumParameters: 1, pParameters: &rs_param, ..Default::default() },
        D3D_ROOT_SIGNATURE_VERSION_1,
        &mut rs_blob,
        None,
    )
    .unwrap();
    let rs_blob = rs_blob.unwrap();
    let gfx_rs: ID3D12RootSignature = dev
        .CreateRootSignature(
            0,
            std::slice::from_raw_parts(rs_blob.GetBufferPointer() as *const u8, rs_blob.GetBufferSize()),
        )
        .unwrap();
    let mut gdesc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(gfx_rs.clone())),
        VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs_bc.as_ptr() as *const c_void, BytecodeLength: vs_bc.len() },
        PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps_bc.as_ptr() as *const c_void, BytecodeLength: ps_bc.len() },
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: true.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
            DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
            StencilEnable: true.into(),
            StencilReadMask: 0xFF,
            StencilWriteMask: 0x00,
            FrontFace: D3D12_DEPTH_STENCILOP_DESC {
                StencilFailOp: D3D12_STENCIL_OP_KEEP,
                StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
                StencilPassOp: D3D12_STENCIL_OP_KEEP,
                StencilFunc: D3D12_COMPARISON_FUNC_EQUAL,
            },
            BackFace: D3D12_DEPTH_STENCILOP_DESC {
                StencilFailOp: D3D12_STENCIL_OP_KEEP,
                StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
                StencilPassOp: D3D12_STENCIL_OP_KEEP,
                StencilFunc: D3D12_COMPARISON_FUNC_EQUAL,
            },
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
        NumRenderTargets: 1,
        DSVFormat: DXGI_FORMAT_D24_UNORM_S8_UINT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    gdesc.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xF;
    gdesc.RTVFormats[0] = DXGI_FORMAT_R32_UINT;
    let gfx_pso_res: windows::core::Result<ID3D12PipelineState> = dev.CreateGraphicsPipelineState(&gdesc);
    drop(std::mem::ManuallyDrop::into_inner(gdesc.pRootSignature));
    let gfx_pso = gfx_pso_res.expect("create EQUAL depth+stencil graphics PSO");

    // 256x256 R32_UINT render target to capture pass/fail for every k in 0..=65535.
    let mut rtv_res: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: W as u64,
            Height: H,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        None,
        &mut rtv_res,
    )
    .unwrap();
    let rtv_res = rtv_res.unwrap();
    let rtv_handle = rtv_heap.GetCPUDescriptorHandleForHeapStart();
    dev.CreateRenderTargetView(&rtv_res, None, rtv_handle);

    // Upload buffers for all 65,536 u16 depth values (row pitch 512) and 256x256 u8 stencil values (0xA5).
    let make_buf = |ty: D3D12_HEAP_TYPE, bytes: u64, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
        let mut r: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            },
            state,
            None,
            &mut r,
        )
        .unwrap();
        r.unwrap()
    };
    let up_depth = make_buf(D3D12_HEAP_TYPE_UPLOAD, (W * 2 * H) as u64, D3D12_RESOURCE_STATE_GENERIC_READ);
    {
        let mut p = std::ptr::null_mut();
        up_depth.Map(0, None, Some(&mut p)).unwrap();
        let dst = std::slice::from_raw_parts_mut(p as *mut u16, (W * H) as usize);
        for k in 0u32..(W * H) {
            dst[k as usize] = k as u16;
        }
        up_depth.Unmap(0, None);
    }
    let up_stencil = make_buf(D3D12_HEAP_TYPE_UPLOAD, (W * H) as u64, D3D12_RESOURCE_STATE_GENERIC_READ);
    {
        let mut p = std::ptr::null_mut();
        up_stencil.Map(0, None, Some(&mut p)).unwrap();
        std::ptr::write_bytes(p as *mut u8, 0xA5, (W * H) as usize);
        up_stencil.Unmap(0, None);
    }
    let rb_rtv = make_buf(D3D12_HEAP_TYPE_READBACK, (W * 4 * H) as u64, D3D12_RESOURCE_STATE_COPY_DEST);
    let rb_depth_twin = make_buf(D3D12_HEAP_TYPE_READBACK, (W * 2 * H) as u64, D3D12_RESOURCE_STATE_COPY_DEST);
    let rb_stencil_twin = make_buf(D3D12_HEAP_TYPE_READBACK, (W * H) as u64, D3D12_RESOURCE_STATE_COPY_DEST);

    // Adopt the device and command list so `dev_create_committed_resource_x`, `dev_create_uav_checked_x`,
    // `list_x::resource_barrier_x`, and `list_x::clear_depth_stencil_x` execute the exact title path.
    let d = dev.as_raw();
    adopt(d, Kind::Device);
    let lraw = raw_list.as_raw();
    adopt(lraw, Kind::CommandList);

    let mut heap_raw = std::ptr::null_mut();
    let hr = dev_create_descriptor_heap_x(d, &[0, 4, 1, 0], &ID3D12DescriptorHeap::IID as *const _ as *const GUID, &mut heap_raw);
    assert!(hr >= 0 && !heap_raw.is_null());
    let _heap = ID3D12DescriptorHeap::from_raw(heap_raw);
    let base = console_heap::start(heap_raw as usize).unwrap();

    // Console DXGI_FORMAT_D16_UNORM_S8_UINT (118) with ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS -> PC R24G8_TYPELESS (44).
    let console = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: W as u64,
        Height: H,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT(118),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut depth_raw = std::ptr::null_mut();
    let hr = dev_create_committed_resource_x(
        d,
        &props as *const _ as usize,
        0,
        &console as *const _ as usize,
        D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as usize,
        0,
        &ID3D12Resource::IID as *const _ as *const GUID,
        &mut depth_raw,
    );
    assert!(hr >= 0 && !depth_raw.is_null(), "create console D16S8 depth+UAV: {hr:#x}");
    let depth = ID3D12Resource::from_raw(depth_raw);
    assert_eq!(depth.GetDesc().Format, DXGI_FORMAT_R24G8_TYPELESS);

    let dsv_handle = dsv_heap.GetCPUDescriptorHandleForHeapStart();
    dev_create_dsv_x(
        d,
        depth_raw,
        &D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT_D24_UNORM_S8_UINT, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, ..Default::default() },
        dsv_handle.ptr as u64,
    );

    // Create plane-0 depth UAV (console format 119 = R16_UNORM_X8_TYPELESS -> R16_TYPELESS twin) and plane-1 stencil UAV (120 -> R8_TYPELESS twin).
    dev_create_uav_checked_x(d, depth_raw, std::ptr::null_mut(), &uav(DXGI_FORMAT(119), 0), base);
    dev_create_uav_checked_x(d, depth_raw, std::ptr::null_mut(), &uav(DXGI_FORMAT(120), 1), base + console_heap::SLOT as u64);
    let depth_twin_raw = depth_uav::depth_twin_of(depth_raw as usize).expect("D16S8 depth twin created");
    let stencil_twin_raw = depth_uav::twin_of(depth_raw as usize).expect("D16S8 stencil twin created");
    let depth_twin = ID3D12Resource::from_raw_borrowed(&(depth_twin_raw as *mut c_void)).unwrap().clone();
    let stencil_twin = ID3D12Resource::from_raw_borrowed(&(stencil_twin_raw as *mut c_void)).unwrap().clone();
    assert_eq!(depth_twin.GetDesc().Format, DXGI_FORMAT_R16_TYPELESS);
    assert_eq!(stencil_twin.GetDesc().Format, DXGI_FORMAT_R8_TYPELESS);

    // Raw PC vtable helpers on `lraw` for direct test setup/draw commands.
    let pc_barrier = std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void, u32, *const [u32; 8])>(orig_fn(lraw, 26));
    let pc_copy_tex = std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void, *const D3D12_TEXTURE_COPY_LOCATION, u32, u32, u32, *const D3D12_TEXTURE_COPY_LOCATION, *const D3D12_BOX)>(orig_fn(lraw, 16));
    let pc_close = std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void) -> i32>(orig_fn(lraw, 9));
    let pc_set_gfx_rs = std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void, *mut c_void)>(orig_fn(lraw, 30));
    let pc_set_gfx_consts = std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void, u32, u32, *const u32, u32)>(orig_fn(lraw, 36));
    let pc_set_pso = std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void, *mut c_void)>(orig_fn(lraw, 25));
    let pc_ia_topo = std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void, i32)>(orig_fn(lraw, 20));
    let pc_rs_vp = std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void, u32, *const D3D12_VIEWPORT)>(orig_fn(lraw, 21));
    let pc_rs_sc = std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void, u32, *const windows::Win32::Foundation::RECT)>(orig_fn(lraw, 22));
    let pc_om_rt = std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void, u32, *const D3D12_CPU_DESCRIPTOR_HANDLE, i32, *const D3D12_CPU_DESCRIPTOR_HANDLE)>(orig_fn(lraw, 46));
    let pc_om_st = std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void, u32)>(orig_fn(lraw, 24));
    let pc_clear_rtv = std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void, D3D12_CPU_DESCRIPTOR_HANDLE, *const f32, u32, *const windows::Win32::Foundation::RECT)>(orig_fn(lraw, 48));
    let pc_draw = std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32)>(orig_fn(lraw, 12));

    let tr = |res: usize, before: u32, after: u32| [0u32, 0, res as u32, (res as u64 >> 32) as u32, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after, 0];
    let sub_loc = |res: usize| D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::transmute_copy(&res),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let buf_loc = |res: usize, fmt: DXGI_FORMAT, pitch: u32| D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::transmute_copy(&res),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: fmt, Width: W, Height: H, Depth: 1, RowPitch: pitch },
            },
        },
    };

    // 1. Clear depth=0, stencil=0 via title hook, then enter UNORDERED_ACCESS via `resource_barrier_x`
    //    (lazily backing both twins and staging buffers).
    list_x::clear_depth_stencil_x(lraw, dsv_handle.ptr, 3, 0.0, 0, 0, std::ptr::null());
    let b_in = tr(depth_raw as usize, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32);
    list_x::resource_barrier_x(lraw, 1, &b_in);

    // 2. Write all 65,536 u16 values into depth_twin and 0xA5 into stencil_twin (simulating compute111).
    let to_dst = [
        tr(depth_twin_raw, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32),
        tr(stencil_twin_raw, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32),
    ];
    pc_barrier(lraw, 2, to_dst.as_ptr());
    pc_copy_tex(lraw, &sub_loc(depth_twin_raw), 0, 0, 0, &buf_loc(up_depth.as_raw() as usize, DXGI_FORMAT_R16_TYPELESS, W * 2), std::ptr::null());
    pc_copy_tex(lraw, &sub_loc(stencil_twin_raw), 0, 0, 0, &buf_loc(up_stencil.as_raw() as usize, DXGI_FORMAT_R8_TYPELESS, W), std::ptr::null());
    let to_uav = [
        tr(depth_twin_raw, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32),
        tr(stencil_twin_raw, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32),
    ];
    pc_barrier(lraw, 2, to_uav.as_ptr());

    // 3. Bind `gfx_pso` BEFORE `resource_barrier_x` (tracking it via `on_set_pipeline_state`) and
    //    do NOT re-bind it after `resource_barrier_x` so the test also proves `plane_copies_on`
    //    restores the bound graphics PSO after dispatching `D24Convert`.
    pc_set_pso(lraw, gfx_pso.as_raw());
    list_x::on_set_pipeline_state(lraw, gfx_pso.as_raw() as usize);

    // 4. Leave UNORDERED_ACCESS -> DEPTH_READ via `resource_barrier_x`: runs stencil copy + D24Convert R16ToD24!
    let b_out = tr(depth_raw as usize, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, D3D12_RESOURCE_STATE_DEPTH_READ.0 as u32);
    list_x::resource_barrier_x(lraw, 1, &b_out);

    // 5. Draw all 65,536 points with DEPTH_FUNC=EQUAL & STENCIL_FUNC=EQUAL (ref=0xA5):
    //    pass 1 writes 1u on exact match `vid`; pass 2 tries to write 2u on mismatch `vid ^ 1`.
    let zero = [0.0f32; 4];
    pc_clear_rtv(lraw, rtv_handle, zero.as_ptr(), 0, std::ptr::null());
    let vp = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: W as f32, Height: H as f32, MinDepth: 0.0, MaxDepth: 1.0 };
    let sc = windows::Win32::Foundation::RECT { left: 0, top: 0, right: W as i32, bottom: H as i32 };
    pc_set_gfx_rs(lraw, gfx_rs.as_raw());
    pc_ia_topo(lraw, D3D_PRIMITIVE_TOPOLOGY_POINTLIST.0);
    pc_rs_vp(lraw, 1, &vp);
    pc_rs_sc(lraw, 1, &sc);
    pc_om_rt(lraw, 1, &rtv_handle, 0, &dsv_handle);
    pc_om_st(lraw, 0xA5);
    let pass1 = [0u32, 1u32];
    pc_set_gfx_consts(lraw, 0, 2, pass1.as_ptr(), 0);
    pc_draw(lraw, W * H, 1, 0, 0);
    let pass2 = [1u32, 2u32];
    pc_set_gfx_consts(lraw, 0, 2, pass2.as_ptr(), 0);
    pc_draw(lraw, W * H, 1, 0, 0);

    // Copy RTV to readback.
    let rtv_src = tr(rtv_res.as_raw() as usize, D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
    pc_barrier(lraw, 1, &rtv_src);
    pc_copy_tex(lraw, &buf_loc(rb_rtv.as_raw() as usize, DXGI_FORMAT_R32_UINT, W * 4), 0, 0, 0, &sub_loc(rtv_res.as_raw() as usize), std::ptr::null());

    // 6. Test plane -> twin (`D24ToR16`) + `ClearDepthStencilView` invalidation:
    //    DEPTH_READ -> DEPTH_WRITE, clear (0.5, 0x3C), DEPTH_WRITE -> UNORDERED_ACCESS, read back both twins.
    let b_dw = tr(depth_raw as usize, D3D12_RESOURCE_STATE_DEPTH_READ.0 as u32, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
    list_x::resource_barrier_x(lraw, 1, &b_dw);
    list_x::clear_depth_stencil_x(lraw, dsv_handle.ptr, 3, 0.5, 0x3C, 0, std::ptr::null());
    list_x::resource_barrier_x(lraw, 1, &b_in);

    let twins_src = [
        tr(depth_twin_raw, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32),
        tr(stencil_twin_raw, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32),
    ];
    pc_barrier(lraw, 2, twins_src.as_ptr());
    pc_copy_tex(lraw, &buf_loc(rb_depth_twin.as_raw() as usize, DXGI_FORMAT_R16_TYPELESS, W * 2), 0, 0, 0, &sub_loc(depth_twin_raw), std::ptr::null());
    pc_copy_tex(lraw, &buf_loc(rb_stencil_twin.as_raw() as usize, DXGI_FORMAT_R8_TYPELESS, W), 0, 0, 0, &sub_loc(stencil_twin_raw), std::ptr::null());

    let hr_close = pc_close(lraw);
    if hr_close < 0 {
        let mut fp0 = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let dd = depth.GetDesc();
        let mut tot = 0u64;
        let orig_fp: unsafe extern "system" fn(*mut c_void, *const D3D12_RESOURCE_DESC, u32, u32, u64, *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT, *mut u32, *mut u64, *mut u64) =
            std::mem::transmute(orig_fn(d, 38));
        orig_fp(d, &dd, 0, 1, 0, &mut fp0, std::ptr::null_mut(), std::ptr::null_mut(), &mut tot);
        eprintln!("DIAG R24G8 plane0 GetCopyableFootprints: fmt={:?} pitch={} tot={} close_hr={:#x}", fp0.Footprint.Format, fp0.Footprint.RowPitch, tot, hr_close as u32);
        if let Ok(iq) = dev.cast::<ID3D12InfoQueue>() {
            let n = iq.GetNumStoredMessages();
            for i in 0..n.min(20) {
                let mut len = 0usize;
                let _ = iq.GetMessage(i, None, &mut len);
                let mut buf = vec![0u8; len];
                if iq.GetMessage(i, Some(buf.as_mut_ptr() as *mut D3D12_MESSAGE), &mut len).is_ok() {
                    let msg = &*(buf.as_ptr() as *const D3D12_MESSAGE);
                    let s = std::slice::from_raw_parts(msg.pDescription, msg.DescriptionByteLength.saturating_sub(1));
                    eprintln!("D3D12_DEBUG[{i}]: {}", String::from_utf8_lossy(s));
                }
            }
        }
    }
    assert!(hr_close >= 0, "close list failed: {:#x}", hr_close as u32);
    if let Ok(iq) = dev.cast::<ID3D12InfoQueue>() {
        let mut errors = Vec::new();
        for i in 0..iq.GetNumStoredMessages() {
            let mut len = 0usize;
            let _ = iq.GetMessage(i, None, &mut len);
            let mut buf = vec![0u8; len];
            if iq.GetMessage(i, Some(buf.as_mut_ptr() as *mut D3D12_MESSAGE), &mut len).is_ok() {
                let msg = &*(buf.as_ptr() as *const D3D12_MESSAGE);
                if matches!(msg.Severity, D3D12_MESSAGE_SEVERITY_CORRUPTION | D3D12_MESSAGE_SEVERITY_ERROR) {
                    let s = std::slice::from_raw_parts(msg.pDescription, msg.DescriptionByteLength.saturating_sub(1));
                    errors.push(String::from_utf8_lossy(s).into_owned());
                }
            }
        }
        assert!(errors.is_empty(), "D3D12 Debug Layer reported errors (hw={use_hardware}): {errors:#?}");
    }
    super::super::super::vram::before_execute(&queue);
    queue.ExecuteCommandLists(&[Some(raw_list.cast().unwrap())]);
    let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
    queue.Signal(&fence, 1).unwrap();
    crate::gpu::fence::wait(&fence, 1, &dev, None, 10_000).expect("GPU work completed");

    // Verify ALL 65,536 depth+stencil EQUAL pixels passed pass 1 and rejected pass 2!
    {
        let mut p = std::ptr::null_mut();
        rb_rtv.Map(0, None, Some(&mut p)).unwrap();
        let vals = std::slice::from_raw_parts(p as *const u32, (W * H) as usize);
        let mut misses = Vec::new();
        let mut false_passes = Vec::new();
        for (k, &v) in vals.iter().enumerate() {
            if v == 0 {
                if misses.len() < 16 {
                    misses.push(k);
                }
            } else if v != 1 {
                if false_passes.len() < 16 {
                    false_passes.push((k, v));
                }
            }
        }
        rb_rtv.Unmap(0, None);
        assert!(
            misses.is_empty() && false_passes.is_empty(),
            "D16S8->R24G8 EQUAL test (hw={use_hardware}): misses={misses:?}, false_passes={false_passes:?}"
        );
    }

    // Verify plane -> twin unpack of depth=0.5 (32768) and stencil=0x3C.
    {
        let mut p = std::ptr::null_mut();
        rb_depth_twin.Map(0, None, Some(&mut p)).unwrap();
        let vals = std::slice::from_raw_parts(p as *const u16, (W * H) as usize);
        // Hardware ClearDepthStencilView(0.5) writes round(0.5 * 16777215) = 8388608 (or 8388607),
        // which unpacks to 32768 (or 32767) in u16 UNORM.
        assert!(
            vals.iter().all(|&v| v == 32768 || v == 32767),
            "D24ToR16 unpack of 0.5 depth failed (hw={use_hardware}): first={:?}",
            &vals[..8]
        );
        rb_depth_twin.Unmap(0, None);
    }
    {
        let mut p = std::ptr::null_mut();
        rb_stencil_twin.Map(0, None, Some(&mut p)).unwrap();
        let vals = std::slice::from_raw_parts(p as *const u8, (W * H) as usize);
        assert!(
            vals.iter().all(|&v| v == 0x3C),
            "stencil plane->twin copy of 0x3C failed (hw={use_hardware}): first={:x?}",
            &vals[..8]
        );
        rb_stencil_twin.Unmap(0, None);
    }
}

#[test]
fn gpu_d16s8_depth_uav_twin_matches_equal_for_all_65536_values_on_warp() {
    if !in_child("gpu_d16s8_depth_uav_twin_matches_equal_for_all_65536_values_on_warp") {
        return;
    }
    unsafe { run_exhaustive_d16s8_depth_uav_test(false) };
}

#[test]
fn gpu_d16s8_depth_uav_twin_matches_equal_for_all_65536_values_on_hardware() {
    if !in_child("gpu_d16s8_depth_uav_twin_matches_equal_for_all_65536_values_on_hardware") {
        return;
    }
    unsafe { run_exhaustive_d16s8_depth_uav_test(true) };
}

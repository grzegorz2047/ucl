#![cfg(feature = "t-d3d12x-real")]
use super::*;

#[test]
fn custom_write_back_only_stays_coherent_for_small_copy_dest_buffers() {
    let rb = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let custom_wb = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    };
    let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST.0 as u32;
    let gen_read = D3D12_RESOURCE_STATE_GENERIC_READ.0 as u32;
    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let none = D3D12_RESOURCE_FLAG_NONE;

    assert!(is_coherent_readback_buffer(&rb, copy_dest, none, 4 << 20));
    assert!(!is_coherent_readback_buffer(&rb, copy_dest, none, COHERENT_READBACK_MAX + 0x1_0000));
    assert!(is_cpu_readback_buffer(&rb, copy_dest, none));

    // General CUSTOM+WRITE_BACK buffers route to sparse VRAM, not coherent Window 3.
    assert!(!is_coherent_readback_buffer(&custom_wb, gen_read, none, 4 << 20));
    assert!(!is_cpu_readback_buffer(&custom_wb, gen_read, none));
    assert!(!is_coherent_readback_buffer(&custom_wb, copy_dest, uav, 4 << 20));
    assert!(!is_cpu_readback_buffer(&custom_wb, copy_dest, uav));

    // Small non-UAV COPY_DEST CUSTOM+WRITE_BACK buffers may use coherent Window 3; larger ones spill.
    assert!(is_coherent_readback_buffer(&custom_wb, copy_dest, none, 4 << 20));
    assert!(!is_coherent_readback_buffer(&custom_wb, copy_dest, none, COHERENT_CUSTOM_WB_MAX + 0x1_0000));
    assert!(is_cpu_readback_buffer(&custom_wb, copy_dest, none));

    // Explicit UPLOAD buffers prefer non-shadowed coherent UMA under Wine up to COHERENT_UPLOAD_MAX.
    let upload = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
    let default = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    assert!(is_coherent_upload_buffer(&upload, none, 24 << 20, true, false));
    assert!(is_coherent_upload_buffer(&upload, none, COHERENT_UPLOAD_MAX, true, false));
    assert!(!is_coherent_upload_buffer(&upload, none, COHERENT_UPLOAD_MAX + 0x1_0000, true, false));
    assert!(!is_coherent_upload_buffer(&upload, none, 24 << 20, false, false));
    assert!(!is_coherent_upload_buffer(&upload, none, 24 << 20, true, true));
    assert!(!is_coherent_upload_buffer(&upload, uav, 24 << 20, true, false));
    assert!(!is_coherent_upload_buffer(&default, none, 24 << 20, true, false));
    assert!(!is_coherent_upload_buffer(&custom_wb, none, 24 << 20, true, false));
    assert!(!is_coherent_upload_buffer(&rb, none, 24 << 20, true, false));
}

/// Bug #4: `place_console_buffer` coherent fallback must strip console-only resource flags
/// and state bits before creating the cross-adapter placed resource.
#[test]
fn coherent_buffer_sanitizes_console_flags_and_state() {
    let raw_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0x10_0000,
        Width: 0x1_0000,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT(0x101), // console layout
        Flags: D3D12_RESOURCE_FLAGS(0x0130_0000 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0),
        ..Default::default()
    };
    let console_state = 0x0010_0000usize | (D3D12_RESOURCE_STATE_COPY_DEST.0 as usize);

    let (clean, st) = sanitize_coherent_buffer(&raw_desc, console_state, true);
    assert_eq!(clean.Alignment, 0);
    assert_eq!(clean.Layout, D3D12_TEXTURE_LAYOUT_ROW_MAJOR);
    assert_eq!(
        clean.Flags,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER
    );
    assert_eq!(st, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32);

    // Verify against a real D3D12 device: raw console flags/state are rejected, sanitized succeeds.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
        }
        let dev = dev.expect("D3D12 device");
        if let Ok(dev3) = dev.cast::<ID3D12Device3>() {
            use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
            let mem = VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!mem.is_null());
            if let Ok(heap) = dev3.OpenExistingHeapFromAddress::<ID3D12Heap>(mem) {
                let mut unsanitized = raw_desc;
                unsanitized.Flags |= D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
                unsanitized.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                unsanitized.Alignment = 0;
                let mut r_bad: Option<ID3D12Resource> = None;
                assert!(
                    dev.CreatePlacedResource(&heap, 0, &unsanitized, D3D12_RESOURCE_STATES(console_state as i32), None, &mut r_bad).is_err(),
                    "PC D3D12 must reject unsanitized console flags/state"
                );
                let mut r_ok: Option<ID3D12Resource> = None;
                dev.CreatePlacedResource(&heap, 0, &clean, D3D12_RESOURCE_STATES(st as i32), None, &mut r_ok)
                    .expect("sanitized coherent buffer must succeed on PC D3D12");
                assert!(r_ok.is_some());
                drop(r_ok);

                // Upload-buffer GENERIC_READ state (0x8c3 / 0xac3) also places cleanly on the coherent heap.
                let (upload_clean, upload_st) = sanitize_coherent_buffer(
                    &D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..raw_desc },
                    0x8c3,
                    true,
                );
                let mut r_upload: Option<ID3D12Resource> = None;
                dev.CreatePlacedResource(&heap, 0, &upload_clean, D3D12_RESOURCE_STATES(upload_st as i32), None, &mut r_upload)
                    .expect("sanitized coherent upload buffer must succeed on PC D3D12");
                assert!(r_upload.is_some());
                drop(r_upload);
                drop(heap);
            }
            // D3D12CreateDevice gives the process's one device: once another test adopted it,
            // r_ok was adopted too, and its last Release is held (`late_release`) while a
            // queue of another test still has work. The heap pins `mem` until then (#1487).
            let start = std::time::Instant::now();
            let mut freed = VirtualFree(mem, 0, MEM_RELEASE);
            while freed == 0 && start.elapsed() < std::time::Duration::from_secs(10) {
                std::thread::sleep(std::time::Duration::from_millis(5));
                freed = VirtualFree(mem, 0, MEM_RELEASE);
            }
            assert_ne!(freed, 0, "the heap's pages were not let go within 10 s");
        }
    }
}

/// Bug #5: `CopyDescriptors` and `CopyDescriptorsSimple` must remap `XBOX_EXTRA_CBV_SRV_UAV`
/// (`4`) to `D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV` (`0`) on both console and PC paths.
#[test]
fn copy_descriptors_remaps_xbox_extra_cbv_srv_uav_to_pc_enum() {
    use std::cell::RefCell;

    assert_eq!(pc_heap_type(XBOX_EXTRA_CBV_SRV_UAV), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32);
    assert_eq!(pc_heap_type(0), 0);
    assert_eq!(pc_heap_type(1), 1);
    assert_eq!(pc_heap_type(2), 2);
    assert_eq!(pc_heap_type(3), 3);

    thread_local! {
        static SIMPLE_TYPES: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
        static RANGE_TYPES: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    }

    unsafe extern "system" fn fake_copy_simple(_this: *mut c_void, _n: u32, _dst: u64, _src: u64, ty: u32) {
        SIMPLE_TYPES.with(|v| v.borrow_mut().push(ty));
    }
    #[allow(clippy::too_many_arguments)]
    unsafe extern "system" fn fake_copy_ranges(
        _this: *mut c_void,
        _nd: u32,
        _dsts: *const u64,
        _dsizes: *const u32,
        _ns: u32,
        _srcs: *const u64,
        _ssizes: *const u32,
        ty: u32,
    ) {
        RANGE_TYPES.with(|v| v.borrow_mut().push(ty));
    }
    // Asked by the RTV bookkeeping of a copy. 0: no handles to follow (and, unlike a made-up
    // size, not kept as the increment of the process's real device).
    unsafe extern "system" fn fake_increment(_this: *mut c_void, _ty: u32) -> u32 {
        0
    }

    #[repr(C)]
    struct FakeDev {
        vt: *const usize,
    }

    let mut orig_vt = [0usize; 32];
    orig_vt[15] = fake_increment as usize;
    orig_vt[23] = fake_copy_ranges as usize;
    orig_vt[24] = fake_copy_simple as usize;
    // (the object's own table too: the increment is asked through it)
    let mut ext_vt = [0usize; 33];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);
    let mut dev = FakeDev {
        // SAFETY: `ext_vt` has 33 entries; `.add(1)` puts `orig_vt` at `ext[-1]`.
        vt: unsafe { ext_vt.as_ptr().add(1) },
    };
    let dev_ptr = &mut dev as *mut FakeDev as *mut c_void;

    SIMPLE_TYPES.with(|v| v.borrow_mut().clear());
    RANGE_TYPES.with(|v| v.borrow_mut().clear());

    unsafe {
        // Non-console PC fallback paths
        dev_copy_descriptors_simple_x(dev_ptr, 1, 0x1000, 0x2000, XBOX_EXTRA_CBV_SRV_UAV);
        dev_copy_descriptors_simple_x(dev_ptr, 1, 0x1000, 0x2000, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0 as u32);
        let (d, s, sz) = ([0x1000u64], [0x2000u64], [1u32]);
        dev_copy_descriptors_x(dev_ptr, 1, d.as_ptr(), sz.as_ptr(), 1, s.as_ptr(), sz.as_ptr(), XBOX_EXTRA_CBV_SRV_UAV);
        dev_copy_descriptors_x(dev_ptr, 1, d.as_ptr(), sz.as_ptr(), 1, s.as_ptr(), sz.as_ptr(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV.0 as u32);

        // Console-slot paths (`copy_console_slots` invoked from both Simple and Ranges)
        let heap_obj = 0x5555_DEADusize;
        if crate::gpu::uma::get().is_some()
            && super::super::console_heap::register(heap_obj, 4, 0x10_0000, 0, 32, false, false, false)
        {
            let start = super::super::console_heap::start(heap_obj).unwrap();
            let dst_h = start + super::super::console_heap::SLOT as u64;
            dev_copy_descriptors_simple_x(dev_ptr, 1, dst_h, start, XBOX_EXTRA_CBV_SRV_UAV);
            let (cd, cs, csz) = ([dst_h], [start], [1u32]);
            dev_copy_descriptors_x(dev_ptr, 1, cd.as_ptr(), csz.as_ptr(), 1, cs.as_ptr(), csz.as_ptr(), XBOX_EXTRA_CBV_SRV_UAV);
            super::super::console_heap::unregister(heap_obj);

            SIMPLE_TYPES.with(|v| assert_eq!(*v.borrow(), vec![0, 1, 0, 0]));
        } else {
            SIMPLE_TYPES.with(|v| assert_eq!(*v.borrow(), vec![0, 1]));
        }
        RANGE_TYPES.with(|v| assert_eq!(*v.borrow(), vec![0, 2]));
    }
}

/// Console #53 / #54 ClearUnorderedAccessViewUint / Float translate their console handles
/// (not the PC #49 / #50 the remap alone gives).
#[test]
fn console_clear_uav_slots_translate_handles() {
    use super::super::list_x as l;
    let slots = console_slots(Kind::CommandList);
    assert!(slots.contains(&(53, l::clear_uav_uint_x as usize)));
    assert!(slots.contains(&(54, l::clear_uav_float_x as usize)));
}

/// Console #106 (`ID3D12GraphicsCommandList1::OMSetDepthBounds` remapped from PC #62) must route
/// through `list_x::set_depth_bounds_x` just like #68 so depth-bounds dedup/restore never goes stale.
#[test]
fn console_depth_bounds_remap_slot_routes_through_list_x() {
    use super::super::list_x as l;
    let slots = console_slots(Kind::CommandList);
    assert!(slots.contains(&(68, l::set_depth_bounds_x as usize)));
    assert!(slots.contains(&(106, l::set_depth_bounds_x as usize)));
}

/// Bug #6: `Kind::DmaList` must install `cl_release` so releasing a DMA command list removes
/// its entry from `list_x::LISTS`.
#[test]
fn dma_list_release_cleans_up_list_state() {
    assert!(
        overrides(Kind::DmaList).iter().any(|&(name, f)| name == "Release" && f == cl_release as usize),
        "Kind::DmaList must override Release with cl_release"
    );

    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
        }
        let dev = dev.expect("D3D12 device");
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).expect("copy alloc");
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None).expect("copy list");
        let raw = list.into_raw();
        let key = raw as usize;

        // Mirror `device_x::create_list`: adopt as CommandList, track via `list_x::on_create`,
        // then re-adopt as `Kind::DmaList`.
        adopt(raw, Kind::CommandList);
        super::super::list_x::on_create(raw, alloc.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COPY);
        readopt(raw, Kind::DmaList);
        assert!(super::super::list_x::has_list_state(key), "DMA list must be tracked in list_x::LISTS");

        // Invoke Release through the adopted vtable slot 2.
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt(raw).add(2));
        assert_eq!(release(raw), 0);
        assert!(!super::super::list_x::has_list_state(key), "releasing DMA list must remove its list_x::LISTS entry");
    }
}

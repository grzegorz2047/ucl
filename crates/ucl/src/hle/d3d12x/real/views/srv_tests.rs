use super::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC1_UNORM_SRGB;

#[test]
fn a_cube_view_becomes_the_cube_array_of_one_cube() {
    let cube = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_BC1_UNORM_SRGB,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
        Shader4ComponentMapping: 0x1688,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            TextureCube: D3D12_TEXCUBE_SRV { MostDetailedMip: 2, MipLevels: 3, ResourceMinLODClamp: 1.5 },
        },
    };
    let v = cube_as_cube_array(&cube).expect("a cube view is rewritten");
    assert_eq!(v.ViewDimension, D3D12_SRV_DIMENSION_TEXTURECUBEARRAY);
    assert_eq!((v.Format, v.Shader4ComponentMapping), (DXGI_FORMAT_BC1_UNORM_SRGB, 0x1688), "format and mapping kept");
    let a = unsafe { v.Anonymous.TextureCubeArray };
    assert_eq!((a.MostDetailedMip, a.MipLevels, a.First2DArrayFace, a.NumCubes), (2, 3, 0, 1));
    assert_eq!(a.ResourceMinLODClamp, 1.5);

    // a cube array and every other view are forwarded as the title made them
    let mut array = cube;
    array.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
    array.Anonymous.TextureCubeArray = D3D12_TEXCUBE_ARRAY_SRV { NumCubes: 2, ..Default::default() };
    assert!(cube_as_cube_array(&array).is_none());
    let mut d2 = cube;
    d2.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    assert!(cube_as_cube_array(&d2).is_none());
}

#[test]
fn a_default_view_of_a_depth_buffer_matches_its_sample_count_and_array_size() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R24_UNORM_X8_TYPELESS, DXGI_FORMAT_R24G8_TYPELESS, DXGI_SAMPLE_DESC};
    for (samples, slices, dimension, dim) in [
        (1, 1, D3D12_SRV_DIMENSION_TEXTURE2D, 4),
        (1, 3, D3D12_SRV_DIMENSION_TEXTURE2DARRAY, 5),
        (4, 1, D3D12_SRV_DIMENSION_TEXTURE2DMS, 6),
        (4, 3, D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY, 7),
    ] {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            DepthOrArraySize: slices,
            MipLevels: 1,
            Format: DXGI_FORMAT_R24G8_TYPELESS,
            SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            ..Default::default()
        };
        let v = pc_srv(&desc, None).expect("a typeless depth buffer gets a view of its own");
        assert_eq!(v.Format, DXGI_FORMAT_R24_UNORM_X8_TYPELESS);
        assert_eq!(v.ViewDimension, dimension, "{samples} samples, {slices} slices");
        let a = &v.Anonymous;
        match dimension {
            D3D12_SRV_DIMENSION_TEXTURE2D => assert_eq!(unsafe { a.Texture2D.MipLevels }, u32::MAX),
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                assert_eq!(unsafe { (a.Texture2DArray.FirstArraySlice, a.Texture2DArray.ArraySize, a.Texture2DArray.MipLevels) }, (0, u32::from(slices), u32::MAX))
            }
            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => {
                assert_eq!(unsafe { (a.Texture2DMSArray.FirstArraySlice, a.Texture2DMSArray.ArraySize) }, (0, u32::from(slices)))
            }
            _ => {}
        }
        // the console view (T#) of the resource without a description
        assert_eq!(resource_dim_to_view(&desc), dim, "{samples} samples, {slices} slices");
        assert_eq!(v.ViewDimension.0, dim);
    }
}

use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

static OBSERVE_COPY_IN_FLIGHT: AtomicBool = AtomicBool::new(false);
static POST_PUBLISH_IN_FLIGHT: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static PRE_COPY_TRACKED_IN_FLIGHT: Mutex<Vec<usize>> = Mutex::new(Vec::new());

pub(super) fn observe_post_publish_in_flight() {
    if OBSERVE_COPY_IN_FLIGHT.load(Ordering::Relaxed) {
        POST_PUBLISH_IN_FLIGHT
            .lock()
            .unwrap()
            .push(super::super::super::console_heap::in_flight_captures_for_test());
    }
}

pub(super) fn observe_pre_copy_tracked_srvs_in_flight() {
    if OBSERVE_COPY_IN_FLIGHT.load(Ordering::Relaxed) {
        PRE_COPY_TRACKED_IN_FLIGHT
            .lock()
            .unwrap()
            .push(super::super::super::console_heap::in_flight_captures_for_test());
    }
}

/// Copying console view slots into a non-shared destination (`d0.shared_srv == 0`) skips
/// registering an in-flight capture under `SLOT_WRITES`, while copying into a shared destination
/// registers and releases immediately inside `copy_console_slots` after `publish_range_for_copy`
/// (when direct republish is not possible) or right before `copy_tracked_srvs` (when deferred
/// tracking finds no materialized direct republishes).
#[test]
fn copy_console_slots_skips_capture_for_non_shared_dst_and_releases_early() {
    const CHILD: &str = "UCL_TEST_COPY_CAPTURE_FAST_PATH_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::real::views::srv_tests::copy_console_slots_skips_capture_for_non_shared_dst_and_releases_early",
            CHILD,
            "copy_console_slots capture fast path",
        );
        return;
    }

    static CPU_COPY_IN_FLIGHT: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    static GLOBAL_COPY_IN_FLIGHT: Mutex<Vec<usize>> = Mutex::new(Vec::new());

    #[repr(C)]
    struct Object {
        vt: *const usize,
    }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 {
        1
    }
    unsafe extern "system" fn orig_copy_simple(_this: *mut c_void, _n: u32, _dst: u64, _src: u64, _ty: u32) {
        CPU_COPY_IN_FLIGHT
            .lock()
            .unwrap()
            .push(super::super::super::console_heap::in_flight_captures_for_test());
    }
    unsafe extern "system" fn global_copy_simple(
        _this: *mut c_void,
        _n: u32,
        _dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        _src: D3D12_CPU_DESCRIPTOR_HANDLE,
        _ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        GLOBAL_COPY_IN_FLIGHT
            .lock()
            .unwrap()
            .push(super::super::super::console_heap::in_flight_captures_for_test());
    }

    let mut orig_vt = [0usize; 25];
    orig_vt[1] = retain as usize;
    orig_vt[2] = retain as usize;
    orig_vt[24] = orig_copy_simple as usize;

    let mut ext_vt = [0usize; 26];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[2] = retain as usize;
    ext_vt[3] = retain as usize;
    ext_vt[25] = global_copy_simple as usize;

    let mut dev = Object { vt: unsafe { ext_vt.as_ptr().add(1) } };
    let mut heap_vt = [0usize; 4];
    heap_vt[1] = retain as usize;
    heap_vt[2] = retain as usize;
    let mut global_heap = Object { vt: heap_vt.as_ptr() };
    let mut null_heap = Object { vt: heap_vt.as_ptr() };
    let mut shared_heap = Object { vt: heap_vt.as_ptr() };
    let mut non_shared_heap = Object { vt: heap_vt.as_ptr() };

    let slot_bytes = super::super::super::console_heap::SLOT as usize;
    let shared_shadow = vec![0u8; 4 * slot_bytes];
    let non_shared_shadow = vec![0u8; 4 * slot_bytes];
    let dev_ptr = &mut dev as *mut Object as *mut c_void;

    let clear_probes = || {
        CPU_COPY_IN_FLIGHT.lock().unwrap().clear();
        GLOBAL_COPY_IN_FLIGHT.lock().unwrap().clear();
        POST_PUBLISH_IN_FLIGHT.lock().unwrap().clear();
        PRE_COPY_TRACKED_IN_FLIGHT.lock().unwrap().clear();
    };

    OBSERVE_COPY_IN_FLIGHT.store(true, Ordering::Relaxed);
    unsafe {
        super::super::super::console_heap::install_test_copy_heaps(
            dev_ptr,
            &mut global_heap as *mut Object as *mut c_void,
            &mut null_heap as *mut Object as *mut c_void,
            &mut shared_heap as *mut Object as usize,
            shared_shadow.as_ptr() as usize,
            &mut non_shared_heap as *mut Object as usize,
            non_shared_shadow.as_ptr() as usize,
        );

        let shared_slot0 = shared_shadow.as_ptr() as u64;
        let shared_slot1 = shared_slot0 + slot_bytes as u64;
        let non_shared_slot0 = non_shared_shadow.as_ptr() as u64;
        let non_shared_slot1 = non_shared_slot0 + slot_bytes as u64;

        // 1. Copy into non-shared destination (from shared or non-shared source): must NOT
        //    register an in-flight capture under SLOT_WRITES.
        clear_probes();
        assert!(copy_console_slots(dev_ptr, 1, non_shared_slot0, shared_slot0, 0));
        assert!(copy_console_slots(dev_ptr, 1, non_shared_slot1, non_shared_slot0, 0));
        assert_eq!(
            *CPU_COPY_IN_FLIGHT.lock().unwrap(),
            vec![0, 0],
            "non-shared destination copies must not register in-flight captures",
        );
        assert!(GLOBAL_COPY_IN_FLIGHT.lock().unwrap().is_empty());
        assert_eq!(*POST_PUBLISH_IN_FLIGHT.lock().unwrap(), vec![0, 0]);
        assert!(PRE_COPY_TRACKED_IN_FLIGHT.lock().unwrap().is_empty());
        assert_eq!(super::super::super::console_heap::in_flight_captures_for_test(), 0);

        // 2. Copy from non-shared staging source into shared destination with tracking off: MUST
        //    register across CPU copy and shared publish, then release immediately during
        //    `publish_range_for_copy` (observed inside `copy_console_slots`, before return).
        clear_probes();
        assert!(copy_console_slots(dev_ptr, 1, shared_slot1, non_shared_slot0, 0));
        assert_eq!(
            *CPU_COPY_IN_FLIGHT.lock().unwrap(),
            vec![1],
            "staging-to-shared copy must keep in-flight capture active across CPU copy",
        );
        assert_eq!(
            *GLOBAL_COPY_IN_FLIGHT.lock().unwrap(),
            vec![1],
            "capture must stay active during shared-heap publish",
        );
        assert_eq!(
            *POST_PUBLISH_IN_FLIGHT.lock().unwrap(),
            vec![0],
            "capture must already be released right after publish_range_for_copy when direct republish is impossible",
        );
        assert!(PRE_COPY_TRACKED_IN_FLIGHT.lock().unwrap().is_empty());
        assert_eq!(super::super::super::console_heap::in_flight_captures_for_test(), 0);

        // 3. SRV tracking on with no deferred textures: `may_republish_direct` is false, so
        //    `publish_range_for_copy` releases early and the `copy_tracked_srvs` path enters with
        //    zero in-flight captures.
        super::super::super::vram::set_srv_tracking_for_test(true);
        let prev_deferred = super::super::super::vram::set_deferred_live_for_test(0);
        clear_probes();
        assert!(copy_console_slots(dev_ptr, 1, shared_slot1, non_shared_slot0, 0));
        assert_eq!(*CPU_COPY_IN_FLIGHT.lock().unwrap(), vec![1]);
        assert_eq!(*GLOBAL_COPY_IN_FLIGHT.lock().unwrap(), vec![1]);
        assert_eq!(
            *POST_PUBLISH_IN_FLIGHT.lock().unwrap(),
            vec![0],
            "tracking on with no deferred textures must release capture inside publish_range_for_copy",
        );
        assert_eq!(
            *PRE_COPY_TRACKED_IN_FLIGHT.lock().unwrap(),
            vec![0],
            "copy_tracked_srvs must run with zero in-flight captures when no deferred textures exist",
        );
        assert_eq!(super::super::super::console_heap::in_flight_captures_for_test(), 0);

        // 4. SRV tracking on with deferred textures live (`may_republish_direct == true`), but
        //    `direct_real` empty: capture stays active past `publish_range_for_copy`, then
        //    `if direct_real.is_empty() { sources.release(); }` releases it BEFORE
        //    `copy_tracked_srvs`.
        super::super::super::vram::set_deferred_live_for_test(1);
        clear_probes();
        assert!(copy_console_slots(dev_ptr, 1, shared_slot1, shared_slot0, 0));
        assert_eq!(*CPU_COPY_IN_FLIGHT.lock().unwrap(), vec![1]);
        assert_eq!(*GLOBAL_COPY_IN_FLIGHT.lock().unwrap(), vec![1]);
        assert_eq!(
            *POST_PUBLISH_IN_FLIGHT.lock().unwrap(),
            vec![1],
            "capture must stay active past publish_range_for_copy while direct republish is possible",
        );
        assert_eq!(
            *PRE_COPY_TRACKED_IN_FLIGHT.lock().unwrap(),
            vec![0],
            "empty direct_real must release capture before copy_tracked_srvs",
        );
        assert_eq!(super::super::super::console_heap::in_flight_captures_for_test(), 0);
        super::super::super::vram::set_deferred_live_for_test(prev_deferred);
        super::super::super::vram::set_srv_tracking_for_test(false);

        // 5. Direct helper check: `publish_range_for_copy(..., false)` releases before drop,
        //    while `keep_capture = true` holds until `sources.release()`.
        let d_slot = super::super::super::console_heap::slot(shared_slot1).unwrap();
        let mut s_early = super::super::super::console_heap::capture_copy_sources(&[None]);
        assert_eq!(super::super::super::console_heap::in_flight_captures_for_test(), 1);
        super::super::super::console_heap::publish_range_for_copy(&d_slot, 1, &mut s_early, false);
        assert_eq!(
            super::super::super::console_heap::in_flight_captures_for_test(),
            0,
            "keep_capture=false must release in-flight registration before sources drops",
        );
        drop(s_early);

        let mut s_keep = super::super::super::console_heap::capture_copy_sources(&[None]);
        super::super::super::console_heap::publish_range_for_copy(&d_slot, 1, &mut s_keep, true);
        assert_eq!(super::super::super::console_heap::in_flight_captures_for_test(), 1);
        s_keep.release();
        assert_eq!(super::super::super::console_heap::in_flight_captures_for_test(), 0);
        drop(s_keep);

        super::super::super::console_heap::clear_test_copy_heaps();
    }
    OBSERVE_COPY_IN_FLIGHT.store(false, Ordering::Relaxed);
}

/// Castable alias placeholders are `4x4, MipLevels=1, DepthOrArraySize=1, Flags=NONE`.
/// Both `dev_create_srv_inner` and `dev_create_uav_inner` MUST inspect `real_res.GetDesc()`
/// (never `placeholder.GetDesc()` or `dummy_desc`) for NULL-desc view synthesis, companion SRVs,
/// and console T#/U# emission across `2048x120 mips=4` atlases and `128x128x6` cubemaps.
#[test]
fn castable_alias_srv_and_uav_inspect_real_res_desc_not_placeholder() {
    const CHILD: &str = "UCL_TEST_CASTABLE_ALIAS_VIEW_GETDESC_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::real::views::srv_tests::castable_alias_srv_and_uav_inspect_real_res_desc_not_placeholder",
            CHILD,
            "castable alias SRV/UAV real_res GetDesc",
        );
        return;
    }

    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP, DXGI_SAMPLE_DESC,
    };

    static SRV_CALLS: Mutex<Vec<(usize, Option<D3D12_SHADER_RESOURCE_VIEW_DESC>)>> = Mutex::new(Vec::new());
    static UAV_CALLS: Mutex<Vec<(usize, Option<D3D12_UNORDERED_ACCESS_VIEW_DESC>)>> = Mutex::new(Vec::new());

    #[repr(C)]
    struct FakeObj {
        vt: *const usize,
    }

    #[repr(C)]
    struct FakeRes {
        vt: *const usize,
        desc: D3D12_RESOURCE_DESC,
    }

    unsafe extern "system" fn noop_ref(_: *mut c_void) -> u32 {
        1
    }
    unsafe extern "system" fn fake_res_get_desc(
        this: *mut c_void,
        out: *mut D3D12_RESOURCE_DESC,
    ) -> *mut D3D12_RESOURCE_DESC {
        out.write((*(this as *const FakeRes)).desc);
        out
    }
    unsafe extern "system" fn orig_create_srv(
        _this: *mut c_void,
        res: *mut c_void,
        desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        _cpu: u64,
    ) {
        SRV_CALLS.lock().unwrap().push((res as usize, desc.as_ref().copied()));
    }
    unsafe extern "system" fn orig_create_uav(
        _this: *mut c_void,
        res: *mut c_void,
        _counter: *mut c_void,
        desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
        _cpu: u64,
    ) {
        UAV_CALLS.lock().unwrap().push((res as usize, desc.as_ref().copied()));
    }
    unsafe extern "system" fn noop_copy_simple(
        _: *mut c_void,
        _: u32,
        _: D3D12_CPU_DESCRIPTOR_HANDLE,
        _: D3D12_CPU_DESCRIPTOR_HANDLE,
        _: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
    }

    let mut orig_vt = [0usize; 25];
    orig_vt[1] = noop_ref as usize;
    orig_vt[2] = noop_ref as usize;
    orig_vt[18] = orig_create_srv as usize;
    orig_vt[19] = orig_create_uav as usize;
    orig_vt[24] = noop_copy_simple as usize;

    let mut ext_vt = [0usize; 26];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[2] = noop_ref as usize;
    ext_vt[3] = noop_ref as usize;
    ext_vt[19] = orig_create_srv as usize;
    ext_vt[20] = orig_create_uav as usize;
    ext_vt[25] = noop_copy_simple as usize;

    let mut dev = FakeObj { vt: unsafe { ext_vt.as_ptr().add(1) } };
    let mut heap_vt = [0usize; 4];
    heap_vt[1] = noop_ref as usize;
    heap_vt[2] = noop_ref as usize;
    let mut global_heap = FakeObj { vt: heap_vt.as_ptr() };
    let mut null_heap = FakeObj { vt: heap_vt.as_ptr() };
    let mut shared_heap = FakeObj { vt: heap_vt.as_ptr() };
    let mut non_shared_heap = FakeObj { vt: heap_vt.as_ptr() };

    let mut res_vt = [0usize; 16];
    res_vt[1] = noop_ref as usize;
    res_vt[2] = noop_ref as usize;
    res_vt[10] = fake_res_get_desc as usize;

    let dummy_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 4,
        Height: 4,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let atlas_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 2048,
        Height: 120,
        DepthOrArraySize: 1,
        MipLevels: 4,
        Format: DXGI_FORMAT_R32_UINT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let cube_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 128,
        Height: 128,
        DepthOrArraySize: 6,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32_UINT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };

    let real_atlas = Box::new(FakeRes { vt: res_vt.as_ptr(), desc: atlas_desc });
    let real_cube = Box::new(FakeRes { vt: res_vt.as_ptr(), desc: cube_desc });
    let ph_atlas_srv = Box::new(FakeRes { vt: res_vt.as_ptr(), desc: dummy_desc });
    let ph_cube_srv = Box::new(FakeRes { vt: res_vt.as_ptr(), desc: dummy_desc });
    let ph_cube_uav = Box::new(FakeRes { vt: res_vt.as_ptr(), desc: dummy_desc });
    let ph_atlas_uav = Box::new(FakeRes { vt: res_vt.as_ptr(), desc: dummy_desc });

    let real_atlas_raw = &*real_atlas as *const FakeRes as usize;
    let real_cube_raw = &*real_cube as *const FakeRes as usize;
    let ph_atlas_srv_raw = &*ph_atlas_srv as *const FakeRes as usize;
    let ph_cube_srv_raw = &*ph_cube_srv as *const FakeRes as usize;
    let ph_cube_uav_raw = &*ph_cube_uav as *const FakeRes as usize;
    let ph_atlas_uav_raw = &*ph_atlas_uav as *const FakeRes as usize;

    let slot_bytes = super::super::super::console_heap::SLOT as usize;
    let shared_shadow = vec![0u8; 4 * slot_bytes];
    let non_shared_shadow = vec![0u8; 4 * slot_bytes];
    let dev_ptr = &mut dev as *mut FakeObj as *mut c_void;

    let read_tsharp = |slot_idx: usize| -> [u32; 8] {
        let mut out = [0u32; 8];
        let base = slot_idx * slot_bytes;
        for (i, w) in out.iter_mut().enumerate() {
            *w = u32::from_le_bytes(shared_shadow[base + i * 4..base + i * 4 + 4].try_into().unwrap());
        }
        out
    };
    let decode_shape = |t: [u32; 8]| -> (u32, u32, u32, u32, u32) {
        let w = (((t[1] >> 30) & 3) | ((t[2] & 0xFFF) << 2)) + 1;
        let h = ((t[2] >> 14) & 0x3FFF) + 1;
        let d = (t[4] & 0x1FFF) + 1;
        let last_level = (t[3] >> 16) & 0xF;
        let max_mip = (t[5] >> 4) & 0xF;
        (w, h, d, last_level, max_mip)
    };

    unsafe {
        super::super::super::console_heap::install_test_copy_heaps(
            dev_ptr,
            &mut global_heap as *mut FakeObj as *mut c_void,
            &mut null_heap as *mut FakeObj as *mut c_void,
            &mut shared_heap as *mut FakeObj as usize,
            shared_shadow.as_ptr() as usize,
            &mut non_shared_heap as *mut FakeObj as usize,
            non_shared_shadow.as_ptr() as usize,
        );

        let _g_atlas_srv = super::super::super::vram::register_test_castable_alias(
            ph_atlas_srv_raw,
            real_atlas_raw,
            &atlas_desc,
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            0x7100_0000,
        );
        let _g_cube_srv = super::super::super::vram::register_test_castable_alias(
            ph_cube_srv_raw,
            real_cube_raw,
            &cube_desc,
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            0x7200_0000,
        );
        let _g_cube_uav = super::super::super::vram::register_test_castable_alias(
            ph_cube_uav_raw,
            real_cube_raw,
            &cube_desc,
            DXGI_FORMAT_R11G11B10_FLOAT,
            0x7300_0000,
        );
        let _g_atlas_uav = super::super::super::vram::register_test_castable_alias(
            ph_atlas_uav_raw,
            real_atlas_raw,
            &atlas_desc,
            DXGI_FORMAT_R11G11B10_FLOAT,
            0x7400_0000,
        );

        // Sanity check: placeholders themselves still report 4x4 mip 1 slices 1.
        let ph_got = ID3D12Resource::from_raw_borrowed(&(ph_atlas_srv_raw as *mut c_void)).unwrap().GetDesc();
        assert_eq!((ph_got.Width, ph_got.Height, ph_got.MipLevels, ph_got.DepthOrArraySize), (4, 4, 1, 1));

        let slot0 = shared_shadow.as_ptr() as u64;
        let slot1 = slot0 + slot_bytes as u64;
        let slot2 = slot0 + 2 * slot_bytes as u64;
        let slot3 = slot0 + 3 * slot_bytes as u64;

        // 1. NULL-desc SRV on 2048x120 mips=4 castable alias.
        SRV_CALLS.lock().unwrap().clear();
        dev_create_srv_inner(dev_ptr, ph_atlas_srv_raw as *mut c_void, std::ptr::null(), slot0, None);
        let srv_calls = std::mem::take(&mut *SRV_CALLS.lock().unwrap());
        assert_eq!(srv_calls.len(), 1);
        assert_eq!(srv_calls[0].0, real_atlas_raw, "PC SRV must bind real_res");
        let srv_d0 = srv_calls[0].1.expect("NULL desc on castable alias synthesizes explicit SRV desc");
        assert_eq!((srv_d0.Format, srv_d0.ViewDimension), (DXGI_FORMAT_R9G9B9E5_SHAREDEXP, D3D12_SRV_DIMENSION_TEXTURE2D));
        assert_eq!(srv_d0.Anonymous.Texture2D.MipLevels, u32::MAX);
        assert_eq!(
            decode_shape(read_tsharp(0)),
            (2048, 120, 1, 3, 3),
            "2048x120 mips=4 SRV T# must carry full extents and MAX_MIP=3 (NOT 4x4)"
        );

        // 2. NULL-desc SRV on 128x128x6 castable alias.
        dev_create_srv_inner(dev_ptr, ph_cube_srv_raw as *mut c_void, std::ptr::null(), slot1, None);
        let srv_calls = std::mem::take(&mut *SRV_CALLS.lock().unwrap());
        assert_eq!(srv_calls.len(), 1);
        assert_eq!(srv_calls[0].0, real_cube_raw, "PC SRV must bind real_res");
        let srv_d1 = srv_calls[0].1.expect("NULL desc on 128x128x6 alias synthesizes TEXTURE2DARRAY");
        assert_eq!((srv_d1.Format, srv_d1.ViewDimension), (DXGI_FORMAT_R9G9B9E5_SHAREDEXP, D3D12_SRV_DIMENSION_TEXTURE2DARRAY));
        assert_eq!(srv_d1.Anonymous.Texture2DArray.ArraySize, 6, "NULL-desc SRV must preserve ArraySize=6");
        assert_eq!(
            decode_shape(read_tsharp(1)),
            (128, 128, 6, 0, 0),
            "128x128x6 SRV T# must carry 128x128x6 (NOT 4x4x1)"
        );

        // 3. NULL-desc UAV on 128x128x6 castable alias (must NOT fall back to null UAV or 4x4x1!).
        UAV_CALLS.lock().unwrap().clear();
        SRV_CALLS.lock().unwrap().clear();
        dev_create_uav_inner(dev_ptr, ph_cube_uav_raw as *mut c_void, std::ptr::null_mut(), std::ptr::null(), slot2, false);
        let uav_calls = std::mem::take(&mut *UAV_CALLS.lock().unwrap());
        let comp_srvs = std::mem::take(&mut *SRV_CALLS.lock().unwrap());
        assert_eq!(uav_calls.len(), 1);
        assert_eq!(uav_calls[0].0, real_cube_raw, "PC UAV must bind real_res (not null placeholder)");
        let uav_d2 = uav_calls[0].1.expect("NULL desc on 128x128x6 UAV alias synthesizes TEXTURE2DARRAY");
        assert_eq!((uav_d2.Format, uav_d2.ViewDimension), (DXGI_FORMAT_R11G11B10_FLOAT, D3D12_UAV_DIMENSION_TEXTURE2DARRAY));
        assert_eq!(uav_d2.Anonymous.Texture2DArray.ArraySize, 6, "NULL-desc UAV must preserve ArraySize=6");
        assert_eq!(comp_srvs.len(), 1);
        assert_eq!(comp_srvs[0].0, real_cube_raw);
        let comp_d2 = comp_srvs[0].1.expect("companion SRV desc");
        assert_eq!(comp_d2.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2DARRAY);
        assert_eq!(comp_d2.Anonymous.Texture2DArray.ArraySize, 6);
        let t2 = read_tsharp(2);
        assert_ne!(t2[1] & crate::gpu::desc::TSHARP_HAS_UAV_BIT, 0, "real UAV T# must mark TSHARP_HAS_UAV_BIT");
        assert_eq!(
            decode_shape(t2),
            (128, 128, 6, 0, 0),
            "128x128x6 UAV T# must carry 128x128x6 (NOT 4x4x1)"
        );

        // 4. Explicit mip-1 UAV on 2048x120 mips=4 castable alias.
        let mip1_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT(0),
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: 1, PlaneSlice: 0 },
            },
        };
        dev_create_uav_inner(dev_ptr, ph_atlas_uav_raw as *mut c_void, std::ptr::null_mut(), &mip1_uav, slot3, false);
        let uav_calls = std::mem::take(&mut *UAV_CALLS.lock().unwrap());
        assert_eq!(uav_calls.len(), 1);
        assert_eq!(uav_calls[0].0, real_atlas_raw);
        let uav_d3 = uav_calls[0].1.expect("explicit UAV desc");
        assert_eq!(uav_d3.Format, DXGI_FORMAT_R11G11B10_FLOAT);
        let t3 = read_tsharp(3);
        assert_ne!(t3[1] & crate::gpu::desc::TSHARP_HAS_UAV_BIT, 0);
        assert_eq!(
            decode_shape(t3),
            (1024, 60, 1, 0, 0),
            "mip-1 UAV T# of 2048x120 atlas must be 1024x60 (NOT 2x2 from 4x4 placeholder)"
        );

        super::super::super::console_heap::clear_test_copy_heaps();
    }
}

/// Strict D3D12 DSV regression test:
/// - `default_dsv` handles all 4 typeless depth formats (`19->20, 39->40, 44->45, 53->55`) across
///   `SampleDesc.Count = 1, 4`, `DepthOrArraySize = 1, 6`, and `TEXTURE1D` / `TEXTURE1DARRAY`.
/// - `dev_create_dsv_x` resolves BOTH NULL desc and non-NULL `DXGI_FORMAT_UNKNOWN` on typeless
///   depth resources to the matching concrete depth format.
#[test]
fn default_dsv_and_dev_create_dsv_x_handle_msaa_arrays_1d_and_unknown_format() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

    let typeless_pairs = [(19i32, 20i32), (39, 40), (44, 45), (53, 55)];
    for &(res_fmt, expected_fmt) in &typeless_pairs {
        assert_eq!(concrete_depth_format(res_fmt), Some(expected_fmt));
        for &(dim, samples, slices, expected_view_dim) in &[
            (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1u32, 1u16, D3D12_DSV_DIMENSION_TEXTURE2D),
            (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1, 6, D3D12_DSV_DIMENSION_TEXTURE2DARRAY),
            (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 4, 1, D3D12_DSV_DIMENSION_TEXTURE2DMS),
            (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 4, 6, D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY),
            (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1, 1, D3D12_DSV_DIMENSION_TEXTURE1D),
            (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1, 6, D3D12_DSV_DIMENSION_TEXTURE1DARRAY),
        ] {
            let rd = D3D12_RESOURCE_DESC {
                Dimension: dim,
                Width: 256,
                Height: if dim == D3D12_RESOURCE_DIMENSION_TEXTURE1D { 1 } else { 256 },
                DepthOrArraySize: slices,
                MipLevels: 1,
                Format: DXGI_FORMAT(res_fmt),
                SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                ..Default::default()
            };
            let dsv = default_dsv(&rd).expect("typeless depth resource must build default DSV");
            assert_eq!(dsv.Format, DXGI_FORMAT(expected_fmt), "fmt {res_fmt} -> {expected_fmt}");
            assert_eq!(dsv.ViewDimension, expected_view_dim, "dim={dim:?} samples={samples} slices={slices}");
            unsafe {
                match expected_view_dim {
                    D3D12_DSV_DIMENSION_TEXTURE1DARRAY => {
                        assert_eq!(dsv.Anonymous.Texture1DArray.ArraySize, u32::from(slices));
                    }
                    D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
                        assert_eq!(dsv.Anonymous.Texture2DArray.ArraySize, u32::from(slices));
                    }
                    D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => {
                        assert_eq!(dsv.Anonymous.Texture2DMSArray.ArraySize, u32::from(slices));
                    }
                    _ => {}
                }
            }
        }
    }

    // Concrete / non-depth formats return None from `concrete_depth_format` and `default_dsv`.
    for concrete in [0, 20, 28, 40, 45, 55] {
        assert_eq!(concrete_depth_format(concrete), None);
        let rd = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(concrete),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 },
            ..Default::default()
        };
        assert!(default_dsv(&rd).is_none());
    }

    // End-to-end `dev_create_dsv_x` with fake device and fake resources: NULL desc AND non-NULL UNKNOWN format.
    static DSV_CALLS: Mutex<Vec<Option<D3D12_DEPTH_STENCIL_VIEW_DESC>>> = Mutex::new(Vec::new());
    #[repr(C)]
    struct FakeDev {
        vt: *const usize,
    }
    #[repr(C)]
    struct FakeRes {
        vt: *const usize,
        desc: D3D12_RESOURCE_DESC,
    }
    unsafe extern "system" fn noop_ref(_: *mut c_void) -> u32 {
        1
    }
    unsafe extern "system" fn fake_get_desc(
        this: *mut c_void,
        out: *mut D3D12_RESOURCE_DESC,
    ) -> *mut D3D12_RESOURCE_DESC {
        out.write((*(this as *const FakeRes)).desc);
        out
    }
    unsafe extern "system" fn capture_create_dsv(
        _this: *mut c_void,
        _res: *mut c_void,
        desc: *const D3D12_DEPTH_STENCIL_VIEW_DESC,
        _cpu: u64,
    ) {
        DSV_CALLS.lock().unwrap().push(desc.as_ref().copied());
    }

    let mut orig_vt = [0usize; 25];
    orig_vt[21] = capture_create_dsv as usize;
    let mut ext_vt = [0usize; 26];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    let mut dev = FakeDev { vt: unsafe { ext_vt.as_ptr().add(1) } };
    let dev_ptr = &mut dev as *mut FakeDev as *mut c_void;

    let mut res_vt = [0usize; 16];
    res_vt[1] = noop_ref as usize;
    res_vt[2] = noop_ref as usize;
    res_vt[10] = fake_get_desc as usize;

    for &(res_fmt, expected_fmt) in &typeless_pairs {
        // 4x MSAA 2D array (6 slices) with NULL desc -> TEXTURE2DMSARRAY + concrete format.
        let msaa_arr = Box::new(FakeRes {
            vt: res_vt.as_ptr(),
            desc: D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 512,
                Height: 512,
                DepthOrArraySize: 6,
                MipLevels: 1,
                Format: DXGI_FORMAT(res_fmt),
                SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                ..Default::default()
            },
        });
        let msaa_ptr = &*msaa_arr as *const FakeRes as *mut c_void;
        DSV_CALLS.lock().unwrap().clear();
        unsafe {
            dev_create_dsv_x(dev_ptr, msaa_ptr, std::ptr::null(), 0x8000);
        }
        let got_null = DSV_CALLS.lock().unwrap().pop().flatten().expect("NULL desc synthesized");
        assert_eq!(got_null.Format, DXGI_FORMAT(expected_fmt));
        assert_eq!(got_null.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY);
        assert_eq!(unsafe { got_null.Anonymous.Texture2DMSArray.ArraySize }, 6);

        // Non-NULL desc with DXGI_FORMAT_UNKNOWN -> resolves concrete depth format and preserves dimension & flags.
        let unk_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DMS,
            Flags: D3D12_DSV_FLAG_READ_ONLY_DEPTH,
            ..Default::default()
        };
        unsafe {
            dev_create_dsv_x(dev_ptr, msaa_ptr, &unk_desc, 0x8008);
        }
        let got_unk = DSV_CALLS.lock().unwrap().pop().flatten().expect("UNKNOWN format resolved");
        assert_eq!(got_unk.Format, DXGI_FORMAT(expected_fmt));
        assert_eq!(got_unk.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2DMS);
        assert_eq!(got_unk.Flags, D3D12_DSV_FLAG_READ_ONLY_DEPTH);
    }
}

#[test]
fn late_castable_srv_fills_unknown_format_and_null_desc() {
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
    };

    static SRV_CALLS: Mutex<Vec<(usize, Option<D3D12_SHADER_RESOURCE_VIEW_DESC>)>> = Mutex::new(Vec::new());
    #[repr(C)]
    struct FakeDev {
        vt: *const usize,
    }
    #[repr(C)]
    struct FakeRes {
        vt: *const usize,
        desc: D3D12_RESOURCE_DESC,
    }
    unsafe extern "system" fn noop_ref(_: *mut c_void) -> u32 {
        1
    }
    unsafe extern "system" fn fake_get_desc(
        this: *mut c_void,
        out: *mut D3D12_RESOURCE_DESC,
    ) -> *mut D3D12_RESOURCE_DESC {
        out.write((*(this as *const FakeRes)).desc);
        out
    }
    unsafe extern "system" fn capture_create_srv(
        _this: *mut c_void,
        res: *mut c_void,
        desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        _cpu: u64,
    ) {
        SRV_CALLS.lock().unwrap().push((res as usize, desc.as_ref().copied()));
    }

    let mut res_vt = [0usize; 16];
    res_vt[1] = noop_ref as usize;
    res_vt[2] = noop_ref as usize;
    res_vt[10] = fake_get_desc as usize;

    let real_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 2048,
        Height: 120,
        DepthOrArraySize: 1,
        MipLevels: 4,
        Format: DXGI_FORMAT_R11G11B10_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let dummy_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 4,
        Height: 4,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let real_obj = Box::new(FakeRes { vt: res_vt.as_ptr(), desc: real_desc });
    let ph_obj = Box::new(FakeRes { vt: res_vt.as_ptr(), desc: dummy_desc });
    let real_raw = &*real_obj as *const FakeRes as usize;
    let ph_raw = &*ph_obj as *const FakeRes as usize;
    let real_ptr = real_raw as *mut c_void;

    let afmt = DXGI_FORMAT_R9G9B9E5_SHAREDEXP.0 as u32;
    unsafe {
        let real_res = ID3D12Resource::from_raw_borrowed(&real_ptr).unwrap();

        // 1. NULL desc -> synthesizes full real_res shape (all mips `u32::MAX`, and `ArraySize=6`
        //    on a 6-slice array rather than 1 from the 4x4 placeholder) with alias format.
        let filled_null = fill_late_castable_srv_desc(None, Some(real_res), afmt, true)
            .expect("NULL desc must synthesize default castable SRV");
        assert_eq!(filled_null.Format, DXGI_FORMAT_R9G9B9E5_SHAREDEXP);
        assert_eq!(filled_null.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);
        assert_eq!(filled_null.Anonymous.Texture2D.MipLevels, u32::MAX);

        let arr_desc = D3D12_RESOURCE_DESC { DepthOrArraySize: 6, ..real_desc };
        let arr_obj = Box::new(FakeRes { vt: res_vt.as_ptr(), desc: arr_desc });
        let arr_ptr = &*arr_obj as *const FakeRes as *mut c_void;
        let arr_res = ID3D12Resource::from_raw_borrowed(&arr_ptr).unwrap();
        let filled_arr = fill_late_castable_srv_desc(None, Some(arr_res), afmt, true)
            .expect("NULL desc on 6-slice array must synthesize TEXTURE2DARRAY");
        assert_eq!(filled_arr.Format, DXGI_FORMAT_R9G9B9E5_SHAREDEXP);
        assert_eq!(filled_arr.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2DARRAY);
        assert_eq!(filled_arr.Anonymous.Texture2DArray.ArraySize, 6);
        assert_eq!(filled_arr.Anonymous.Texture2DArray.MipLevels, u32::MAX);

        // 2. Non-NULL desc with Format == DXGI_FORMAT_UNKNOWN -> fills alias format & preserves mip slice.
        let mut unk_2d = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        unk_2d.Anonymous.Texture2D = D3D12_TEX2D_SRV {
            MostDetailedMip: 1,
            MipLevels: 2,
            PlaneSlice: 0,
            ResourceMinLODClamp: 0.0,
        };
        let filled_unk = fill_late_castable_srv_desc(Some(&unk_2d), Some(real_res), afmt, true)
            .expect("non-NULL UNKNOWN format must fill alias format");
        assert_eq!(filled_unk.Format, DXGI_FORMAT_R9G9B9E5_SHAREDEXP);
        assert_eq!(filled_unk.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);
        assert_eq!(filled_unk.Anonymous.Texture2D.MostDetailedMip, 1);
        assert_eq!(filled_unk.Anonymous.Texture2D.MipLevels, 2);

        // 3. Non-NULL TEXTURECUBE with Format == DXGI_FORMAT_UNKNOWN and rewrite_cube=true ->
        //    fills alias format AND rewrites to TEXTURECUBEARRAY.
        let mut unk_cube = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        unk_cube.Anonymous.TextureCube = D3D12_TEXCUBE_SRV {
            MostDetailedMip: 0,
            MipLevels: 3,
            ResourceMinLODClamp: 0.0,
        };
        let filled_cube = fill_late_castable_srv_desc(Some(&unk_cube), Some(real_res), afmt, true)
            .expect("non-NULL UNKNOWN cube SRV must fill alias format and rewrite cube");
        assert_eq!(filled_cube.Format, DXGI_FORMAT_R9G9B9E5_SHAREDEXP);
        assert_eq!(filled_cube.ViewDimension, D3D12_SRV_DIMENSION_TEXTURECUBEARRAY);
        assert_eq!(filled_cube.Anonymous.TextureCubeArray.NumCubes, 1);
        assert_eq!(filled_cube.Anonymous.TextureCubeArray.MipLevels, 3);

        // 4. Concrete format passes through untouched (`None`).
        let mut concrete = unk_2d;
        concrete.Format = DXGI_FORMAT_R32_UINT;
        assert!(fill_late_castable_srv_desc(Some(&concrete), Some(real_res), afmt, true).is_none());

        // 5. End-to-end no-console-slot `dev_create_srv_inner` with non-NULL `DXGI_FORMAT_UNKNOWN`
        //    on a registered castable alias redirects to `real_res` and fills `R9G9B9E5_SHAREDEXP`.
        let _guard = super::super::super::vram::register_test_castable_alias(
            ph_raw,
            real_raw,
            &real_desc,
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            0x7654_3200,
        );
        let mut orig_vt = [0usize; 25];
        orig_vt[18] = capture_create_srv as usize;
        let mut ext_vt = [0usize; 26];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        let mut dev = FakeDev { vt: ext_vt.as_ptr().add(1) };
        let dev_ptr = &mut dev as *mut FakeDev as *mut c_void;

        SRV_CALLS.lock().unwrap().clear();
        dev_create_srv_inner(dev_ptr, ph_raw as *mut c_void, &unk_2d, 0x9900, None);
        let calls = std::mem::take(&mut *SRV_CALLS.lock().unwrap());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, real_raw, "no-console-slot SRV must redirect to real_res");
        let sent = calls[0].1.expect("non-NULL desc forwarded");
        assert_eq!(sent.Format, DXGI_FORMAT_R9G9B9E5_SHAREDEXP);
        assert_eq!(sent.Anonymous.Texture2D.MostDetailedMip, 1);
        assert_eq!(sent.Anonymous.Texture2D.MipLevels, 2);
    }
}

#[test]
fn non_deferred_texture_srv_and_untracked_copy_skip_global_tracked_srv_writes_lock() {
    const CHILD: &str = "UCL_TEST_SKIP_TRACKED_SRV_WRITES_LOCK_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::real::views::srv_tests::non_deferred_texture_srv_and_untracked_copy_skip_global_tracked_srv_writes_lock",
            CHILD,
            "skip TRACKED_SRV_WRITES for untracked non-deferred SRVs and copies",
        );
        return;
    }

    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    #[repr(C)]
    struct Object {
        vt: *const usize,
    }
    #[repr(C)]
    struct FakeRes {
        vt: *const usize,
        desc: D3D12_RESOURCE_DESC,
    }

    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 {
        1
    }
    unsafe extern "system" fn fake_get_desc(
        this: *mut c_void,
        out: *mut D3D12_RESOURCE_DESC,
    ) -> *mut D3D12_RESOURCE_DESC {
        out.write((*(this as *const FakeRes)).desc);
        out
    }
    unsafe extern "system" fn noop_create_srv(
        _this: *mut c_void,
        _res: *mut c_void,
        _desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        _cpu: u64,
    ) {
    }
    unsafe extern "system" fn noop_copy_simple(
        _this: *mut c_void,
        _n: u32,
        _dst: u64,
        _src: u64,
        _ty: u32,
    ) {
    }

    let mut orig_vt = [0usize; 25];
    orig_vt[1] = retain as usize;
    orig_vt[2] = retain as usize;
    orig_vt[18] = noop_create_srv as usize;
    orig_vt[24] = noop_copy_simple as usize;

    let mut ext_vt = [0usize; 26];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[2] = retain as usize;
    ext_vt[3] = retain as usize;
    ext_vt[19] = noop_create_srv as usize;
    ext_vt[25] = noop_copy_simple as usize;

    let mut dev = Object { vt: unsafe { ext_vt.as_ptr().add(1) } };
    let mut heap_vt = [0usize; 4];
    heap_vt[1] = retain as usize;
    heap_vt[2] = retain as usize;
    let mut global_heap = Object { vt: heap_vt.as_ptr() };
    let mut null_heap = Object { vt: heap_vt.as_ptr() };
    let mut shared_heap = Object { vt: heap_vt.as_ptr() };
    let mut non_shared_heap = Object { vt: heap_vt.as_ptr() };

    let mut res_vt = [0usize; 16];
    res_vt[1] = retain as usize;
    res_vt[2] = retain as usize;
    res_vt[10] = fake_get_desc as usize;
    let tex_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let mut tex = FakeRes { vt: res_vt.as_ptr(), desc: tex_desc };

    let slot_bytes = super::super::super::console_heap::SLOT as usize;
    let shared_shadow = vec![0u8; 4 * slot_bytes];
    let non_shared_shadow = vec![0u8; 4 * slot_bytes];
    let dev_addr = &mut dev as *mut Object as usize;
    let tex_addr = &mut tex as *mut FakeRes as usize;
    let shared_slot0 = shared_shadow.as_ptr() as u64;
    let shared_slot1 = shared_slot0 + slot_bytes as u64;

    super::super::super::vram::set_srv_tracking_for_test(true);
    unsafe {
        super::super::super::console_heap::install_test_copy_heaps(
            dev_addr as *mut c_void,
            &mut global_heap as *mut Object as *mut c_void,
            &mut null_heap as *mut Object as *mut c_void,
            &mut shared_heap as *mut Object as usize,
            shared_shadow.as_ptr() as usize,
            &mut non_shared_heap as *mut Object as usize,
            non_shared_shadow.as_ptr() as usize,
        );
    }

    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };

    // Hold global `TRACKED_SRV_WRITES` across both a non-deferred Texture2D SRV creation into a
    // clean shared slot AND an untracked shared->shared `copy_console_slots`. Neither may block.
    let held_write_lock = super::super::super::vram::lock_tracked_srv_write().expect("srv tracking active");
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        unsafe {
            dev_create_srv_inner(
                dev_addr as *mut c_void,
                tex_addr as *mut c_void,
                &srv_desc,
                shared_slot0,
                None,
            );
            assert!(copy_console_slots(dev_addr as *mut c_void, 1, shared_slot1, shared_slot0, 0));
        }
        let _ = tx.send(());
    });
    assert!(
        rx.recv_timeout(std::time::Duration::from_secs(2)).is_ok(),
        "untracked non-deferred Texture2D SRV or untracked copy deadlocked on TRACKED_SRV_WRITES"
    );
    worker.join().unwrap();
    drop(held_write_lock);

    super::super::super::console_heap::clear_test_copy_heaps();
    super::super::super::vram::set_srv_tracking_for_test(false);
}

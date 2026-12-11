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

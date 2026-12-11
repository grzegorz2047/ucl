use super::*;

#[test]
fn lazy_windows_policy_defaults_to_wine_and_honors_override() {
    assert!(!parse_lazy_windows(None, false));
    assert!(parse_lazy_windows(None, true));
    assert!(parse_lazy_windows(Some("1"), false));
    assert!(parse_lazy_windows(Some("true"), false));
    assert!(parse_lazy_windows(Some("on"), false));
    assert!(!parse_lazy_windows(Some("0"), true));
    assert!(!parse_lazy_windows(Some("false"), true));
    assert!(!parse_lazy_windows(Some("off"), true));
    assert!(parse_lazy_windows(Some("invalid"), true));
    assert!(!parse_lazy_windows(Some("invalid"), false));
}

#[test]
fn lazy_windows_keeps_window_zero_eager_and_defers_upper_sparse_and_views() {
    use crate::gpu::uma::{Uma, MAX_HEAP_WINDOWS, VIEW_WINDOWS, WINDOW};
    let u = Uma::for_runtime_windows(64 << 20, 64 << 20, MAX_HEAP_WINDOWS).expect("16-window UMA");
    assert!(u.is_sparse_window(0));
    assert!(!is_lazy_window_with(&u, 0, true), "window 0 must stay eager");
    assert!(!is_lazy_window_with(&u, 0, false));
    let mut deferred_sparse = 0usize;
    let mut deferred_views = 0usize;
    for k in 0..u.shader_windows() {
        assert!(!is_lazy_window_with(&u, k, false));
        if k > 0 && u.is_sparse_window(k) {
            assert!(is_lazy_window_with(&u, k, true), "upper sparse window {k} should be lazy");
            deferred_sparse += 1;
        } else if u.is_view_window(k) {
            assert!(is_lazy_window_with(&u, k, true), "view window {k} should be lazy");
            deferred_views += 1;
        } else {
            assert!(!is_lazy_window_with(&u, k, true), "non-sparse/view window {k} must not be lazy");
        }
    }
    assert_eq!(deferred_sparse, 2);
    assert_eq!(deferred_views, VIEW_WINDOWS);

    // Range crossing sparse window 1 -> sparse window 2 -> committed window 3 -> view window 4
    let w1_base = u.window(1).0;
    let mask = managed_window_mask_for_range(&u, w1_base + WINDOW - 0x10000, 2 * WINDOW + 0x20000);
    assert_eq!(mask, (1u32 << 1) | (1u32 << 2) | (1u32 << 4));
    assert_eq!(managed_window_mask_for_range(&u, w1_base, 0), 0);
}

#[test]
fn init_releases_created_resources_when_a_later_window_fails() {
    const CHILD: &str = "UCL_TEST_SPARSE_INIT_NO_LEAK_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::sparse::tests::sparse_windows::init_releases_created_resources_when_a_later_window_fails", "--nocapture"])
            .env(CHILD, "1")
            .env("UCL_SPARSE_LAZY_WINDOWS", "0")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use std::sync::atomic::AtomicI32;
    static REFS: AtomicI32 = AtomicI32::new(0);
    static CALLS: AtomicU32 = AtomicU32::new(0);
    #[repr(C)]
    struct FakeObj {
        vt: *const usize,
    }
    unsafe extern "system" fn dev_add_ref(_this: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn dev_release(_this: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn res_add_ref(_this: *mut c_void) -> u32 {
        (REFS.fetch_add(1, Ordering::SeqCst) + 1) as u32
    }
    unsafe extern "system" fn res_release(_this: *mut c_void) -> u32 {
        (REFS.fetch_sub(1, Ordering::SeqCst) - 1).max(0) as u32
    }
    unsafe extern "system" fn res_set_name(_this: *mut c_void, _name: *const u16) -> windows::core::HRESULT {
        windows::core::HRESULT(0)
    }
    unsafe extern "system" fn res_get_va(_this: *mut c_void) -> u64 {
        0x40_0000_0000
    }
    static mut FAKE_RES: FakeObj = FakeObj { vt: std::ptr::null() };
    unsafe extern "system" fn create_reserved(
        _this: *mut c_void,
        _desc: *const D3D12_RESOURCE_DESC,
        _state: D3D12_RESOURCE_STATES,
        _clear: *const D3D12_CLEAR_VALUE,
        _riid: *const windows::core::GUID,
        out: *mut *mut c_void,
    ) -> windows::core::HRESULT {
        let n = CALLS.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            REFS.fetch_add(1, Ordering::SeqCst);
            *out = &raw mut FAKE_RES as *mut c_void;
            windows::core::HRESULT(0)
        } else {
            *out = std::ptr::null_mut();
            windows::Win32::Foundation::E_OUTOFMEMORY
        }
    }
    // ID3D12Device vtable: 1=AddRef, 2=Release, 30=CreateReservedResource
    let mut dev_vt = [0usize; 40];
    dev_vt[1] = dev_add_ref as usize;
    dev_vt[2] = dev_release as usize;
    dev_vt[30] = create_reserved as usize;
    // ID3D12Resource vtable: 1=AddRef, 2=Release, 6=SetName, 11=GetGPUVirtualAddress
    let mut res_vt = [0usize; 16];
    res_vt[1] = res_add_ref as usize;
    res_vt[2] = res_release as usize;
    res_vt[6] = res_set_name as usize;
    res_vt[11] = res_get_va as usize;
    let mut fake_dev = FakeObj { vt: dev_vt.as_ptr() };
    unsafe {
        FAKE_RES.vt = res_vt.as_ptr();
        // Ensure global UMA is initialized with at least 2 sparse windows.
        assert!(crate::gpu::uma::get().is_some(), "UMA init");
        let dev = ID3D12Device::from_raw(&mut fake_dev as *mut _ as *mut c_void);
        let out = init(&dev);
        assert!(out.is_empty(), "init must fail when window 1 returns E_OUTOFMEMORY");
        assert_eq!(CALLS.load(Ordering::SeqCst), 2, "window 0 succeeded and window 1 failed");
        assert_eq!(REFS.load(Ordering::SeqCst), 0, "window 0 resource must be released without leaking");
        std::mem::forget(dev);
    }
}

#[test]
fn push_unmap_tile_ranges_coalesces_contiguous_zero_heap_chunks() {
    let (mut flags, mut offsets, mut counts) = (Vec::new(), Vec::new(), Vec::new());

    // Poison always uses REUSE_SINGLE_TILE regardless of run length.
    push_unmap_tile_ranges(40, 0, true, &mut flags, &mut offsets, &mut counts);
    assert_eq!(flags, vec![D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE]);
    assert_eq!(offsets, vec![0]);
    assert_eq!(counts, vec![40]);

    // Tier 2+ NULL unmap.
    flags.clear();
    offsets.clear();
    counts.clear();
    push_unmap_tile_ranges(40, 0, false, &mut flags, &mut offsets, &mut counts);
    assert_eq!(flags, vec![D3D12_TILE_RANGE_FLAG_NULL]);
    assert!(offsets.is_empty());
    assert_eq!(counts, vec![40]);

    // Tier-1 single-tile fallback uses REUSE_SINGLE_TILE.
    flags.clear();
    offsets.clear();
    counts.clear();
    push_unmap_tile_ranges(40, 1, false, &mut flags, &mut offsets, &mut counts);
    assert_eq!(flags, vec![D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE]);
    assert_eq!(offsets, vec![0]);
    assert_eq!(counts, vec![40]);

    // Tier-1 32-tile (2 MiB) contiguous zero heap splits 70 tiles into 32 + 32 + 6 FLAG_NONE chunks.
    flags.clear();
    offsets.clear();
    counts.clear();
    push_unmap_tile_ranges(70, 32, false, &mut flags, &mut offsets, &mut counts);
    assert_eq!(
        flags,
        vec![D3D12_TILE_RANGE_FLAG_NONE, D3D12_TILE_RANGE_FLAG_NONE, D3D12_TILE_RANGE_FLAG_NONE]
    );
    assert_eq!(offsets, vec![0, 0, 0]);
    assert_eq!(counts, vec![32, 32, 6]);
}

#[test]
fn window_mapped_extents_tracks_counts_and_max_offsets_per_window() {
    let w0 = 0x1_0000_0000usize;
    let w1 = w0 + crate::gpu::uma::WINDOW;
    let w2 = w1 + crate::gpu::uma::WINDOW;
    let keys = [
        w0,
        w0 + 10 * TILE,
        w1 + 3 * TILE,
        w1 + 512 * TILE,
        w1 + 7 * TILE,
        // Outside any known window: ignored.
        0x2000_0000usize,
    ];
    let got = window_mapped_extents_bases(&[w0, w1, w2], keys.into_iter());
    assert_eq!(
        got,
        vec![
            (w0, 2, 11 * TILE),
            (w1, 3, 513 * TILE),
            (w2, 0, 0),
        ]
    );
}

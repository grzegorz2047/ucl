#![cfg(feature = "t-d3d12x-real")]
use super::*;

fn warp_device() -> Option<ID3D12Device> {
    let mut dev: Option<ID3D12Device> = None;
    unsafe {
        let warp = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()).ok()?;
        D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).ok()?;
        adopt(dev.as_ref()?.as_raw(), Kind::Device);
    }
    dev
}

#[test]
fn pc_fence_flags_strips_console_and_upper_bits() {
    let shared = D3D12_FENCE_FLAG_SHARED.0 as usize;
    let cross = D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER.0 as usize;
    let non_mon = D3D12_FENCE_FLAG_NON_MONITORED.0 as usize;
    assert_eq!(pc_fence_flags(0), 0);
    assert_eq!(pc_fence_flags(shared | cross | non_mon), shared | cross | non_mon);
    assert_eq!(pc_fence_flags(0x10000), 0);
    assert_eq!(pc_fence_flags(0x8 | non_mon), non_mon);
    assert_eq!(pc_fence_flags((0xdead_beefusize << 32) | 0x20 | shared), shared);
}

#[test]
fn dev_create_fence_sanitizes_console_flags() {
    const CHILD: &str = "UCL_TEST_FENCE_FLAGS_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::real::fences::flags_tests::dev_create_fence_sanitizes_console_flags",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    let Some(dev) = warp_device() else { return crate::gpu::recomp::runner::skip_test("no WARP device") };
    let riid = &ID3D12Fence::IID as *const windows::core::GUID as *const GUID;
    let shared = D3D12_FENCE_FLAG_SHARED.0 as usize;

    let cases = [
        ("console high bit 0x10000", 7usize, 0x10000usize),
        ("console bit 0x8 + SHARED", 11usize, 0x8usize | shared),
        ("upper 32-bit garbage + console bit 0x20", 13usize, (0xdead_beefusize << 32) | 0x20usize),
    ];

    unsafe {
        for (label, initial, flags) in cases {
            let mut p = std::ptr::null_mut();
            let hr = dev_create_fence(dev.as_raw(), initial, flags, riid, &mut p);
            assert!(hr >= 0 && !p.is_null(), "{label}: CreateFence failed with {hr:#x}");
            let fence = ID3D12Fence::from_raw(p);
            assert_eq!(fence.GetCompletedValue(), initial as u64, "{label}: initial completed value");
            assert!(is_fence(p as usize), "{label}: fence must be tracked");
        }
    }
}

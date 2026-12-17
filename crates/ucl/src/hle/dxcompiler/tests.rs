#![cfg(feature = "t-core-host")]
#[test]
fn the_console_compiler_is_the_pc_one() {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D::Dxc::{IDxcCompiler3, CLSID_DxcCompiler};
    if crate::gpu::recomp::dxc::location().is_err() {
        return;
    }
    let mut p = std::ptr::null_mut();
    let hr = unsafe { super::DxcCreateInstance(&CLSID_DxcCompiler as *const _ as _, &IDxcCompiler3::IID as *const _ as _, &mut p) };
    assert!(hr >= 0 && !p.is_null(), "{hr:#x}");
    drop(unsafe { IDxcCompiler3::from_raw(p) });
    let (m, _) = crate::hle::registry().find_any("DxcCreateInstance").unwrap();
    assert_eq!(m.name, crate::hle::DXCOMPILER);
}

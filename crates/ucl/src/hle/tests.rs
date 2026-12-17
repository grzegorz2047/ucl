#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn default_routes() {
    let r = build(&Config::default());
    let name = |k: &str| r.hle_for(k).map(|m| m.name);
    assert_eq!(name("kernelx.dll"), Some(KERNELX));
    assert_eq!(name("kernel32.dll"), Some(KERNELX));
    assert_eq!(name("api-ms-win-core-file-l1-1-0.dll"), Some(KERNELX));
    assert_eq!(name("xgameruntime.dll"), Some(XGAMERUNTIME));
    assert_eq!(name("d3d12_xs.dll"), Some(D3D12X));
    assert_eq!(name("xaudio2_9.dll"), Some(XAUDIO2));
    assert_eq!(name("mfplat.dll"), Some(MFPLAT));
    assert!(r.hle_for("kernel32.dll").unwrap().aliases_are_system());
    assert!(!r.hle_for("xaudio2_9.dll").unwrap().aliases_are_system());
    assert!(!r.hle_for("mfplat.dll").unwrap().aliases_are_system());
    assert_eq!(name("ucrtbase.dll"), None);
    assert_eq!(name("api-ms-win-crt-runtime-l1-1-0.dll"), None);
}

#[test]
fn aliases_take_precedence() {
    let mut c = Config::default();
    c.aliases.insert("kernel32.dll".into(), "@system".into());
    c.aliases.insert("mystery*.dll".into(), "@stub".into());
    c.aliases.insert("xboxthing.dll".into(), "xgameruntime".into());
    let r = build(&c);
    assert_eq!(r.route("kernel32.dll"), Some(&Route::System));
    assert_eq!(r.route("mystery42.dll"), Some(&Route::Stub));
    assert_eq!(r.hle_for("xboxthing.dll").map(|m| m.name), Some(XGAMERUNTIME));
}

#[test]
fn cross_module_lookup_finds_xmem() {
    let r = build(&Config::default());
    assert_eq!(r.find_any("XMemAlloc").map(|(m, _)| m.name), Some(KERNELX));
}

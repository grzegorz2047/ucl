use super::*;

#[test]
fn env_mode_parsing_and_amd_auto_enable() {
    assert_eq!(parse_mode(None), Mode::Auto);
    assert_eq!(parse_mode(Some("")), Mode::Auto);
    assert_eq!(parse_mode(Some("auto")), Mode::Auto);
    assert_eq!(parse_mode(Some("unknown")), Mode::Auto);

    for off in ["0", "off", "OFF", "false", "False", " 0 "] {
        assert_eq!(parse_mode(Some(off)), Mode::Off, "expected Off for {off:?}");
    }
    for on in ["1", "on", "ON", "true", "True", " 1 "] {
        assert_eq!(parse_mode(Some(on)), Mode::On, "expected On for {on:?}");
    }

    // Auto enables only for AMD (0x1002); On/Off override regardless of vendor.
    assert!(should_enable(Mode::Auto, AMD_VENDOR_ID, false));
    assert!(!should_enable(Mode::Auto, 0x10DE, false)); // NVIDIA
    assert!(!should_enable(Mode::Auto, 0x8086, false)); // Intel
    assert!(!should_enable(Mode::Off, AMD_VENDOR_ID, false));
    assert!(should_enable(Mode::On, 0x10DE, false));
    assert!(should_enable(Mode::On, 0x8086, false));
    // The PS5's RADV reports AMD, but Auto leaves the heartbeat off there; On still forces it.
    assert!(!should_enable(Mode::Auto, AMD_VENDOR_ID, true));
    assert!(should_enable(Mode::On, AMD_VENDOR_ID, true));
    assert!(!should_enable(Mode::Off, AMD_VENDOR_ID, true));
}

#[test]
fn heartbeat_hlsl_compiles_with_d3dcompile() {
    let bc = compile_heartbeat_cs().expect("HEARTBEAT_HLSL failed D3DCompile(cs_5_0)");
    assert!(bc.len() >= 32, "expected valid DXBC container, got {} bytes", bc.len());
    assert_eq!(&bc[..4], b"DXBC", "expected DXBC magic header");
}

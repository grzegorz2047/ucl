#![cfg(feature = "t-core-host")]
use super::*;

fn gpu() -> Gpu {
    Gpu { name: "Radeon RX 9070 (16304 MiB VRAM)".into(), warp: false, shader_model: (6, 6), no_sm66: "x: no SM 6.6".into(), mesh: true, wave_min: 32, wave_max: 64 }
}

fn found(gpu: Gpu) -> Found {
    Found { dxc: Ok(r"C:\dxc".into()), dxc_toolchain: dxc(1, 9), xgameruntime: true, gpu: Ok(gpu) }
}

fn dxc(major: u32, minor: u32) -> crate::gpu::recomp::dxc::Toolchain {
    let dxcompiler = crate::gpu::recomp::dxc::Library { major, minor, ..Default::default() };
    crate::gpu::recomp::dxc::Toolchain { dir: r"C:\dxc".into(), dxcompiler, ..Default::default() }
}

fn levels(f: &Found) -> Vec<Level> {
    checks(f).into_iter().map(|c| c.level).collect()
}

#[test]
fn a_complete_pc_has_nothing_to_report() {
    assert_eq!(levels(&found(gpu())), [Level::Ok, Level::Ok]);
}

#[test]
fn each_missing_piece_is_reported_with_a_fix() {
    let mut f = found(Gpu { shader_model: (6, 5), mesh: false, ..gpu() });
    f.dxc = Err("dxcompiler.dll not found".into());
    f.xgameruntime = false;
    let c = checks(&f);
    assert_eq!(c.iter().map(|c| c.level).collect::<Vec<_>>(), [Level::Ok, Level::Error, Level::Warning, Level::Error, Level::Warning]);
    assert!(c[1].what.contains("has 6.5"), "{:?}", c[1]);
    // UCL's own task queues and networking stand in for the PC runtime's: not missing
    let missing = c[4].what.split(" missing").next().unwrap();
    assert!(missing.contains("dialogs") && !missing.contains("task queues") && !missing.contains("networking"), "{:?}", c[4]);
    assert!(c.iter().filter(|c| c.level != Level::Ok).all(|c| c.fix.is_some()), "{c:?}");
}

#[test]
fn wave_width() {
    // NVIDIA: 32 only – the split form, a note
    let c = checks(&found(Gpu { wave_min: 32, wave_max: 32, ..gpu() }));
    assert_eq!(c[1].level, Level::Note);
    assert!(c[1].what.contains("two 32-lane halves"), "{:?}", c[1]);
    // 64 in range: nothing; 8–16 (neither size): an error
    assert_eq!(levels(&found(Gpu { wave_min: 64, wave_max: 64, ..gpu() })), [Level::Ok, Level::Ok]);
    assert_eq!(levels(&found(Gpu { wave_min: 8, wave_max: 16, ..gpu() }))[1], Level::Error);
}

#[test]
fn an_old_dxc_is_a_note_with_a_fix() {
    let c = checks(&Found { dxc_toolchain: dxc(1, 7), ..found(gpu()) });
    assert_eq!(c.iter().map(|c| c.level).collect::<Vec<_>>(), [Level::Ok, Level::Ok, Level::Note]);
    assert_eq!(c[1].what, r"DXC 1.7: C:\dxc");
    assert!(c[2].what.contains("older than 1.8") && c[2].fix.as_deref().is_some_and(|f| f.contains("UCL_DXC_DIR")), "{:?}", c[2]);
    assert_eq!(levels(&Found { dxc_toolchain: dxc(1, 8), ..found(gpu()) }), [Level::Ok, Level::Ok]);
}

#[test]
fn warp_and_no_device() {
    assert_eq!(levels(&found(Gpu { warp: true, ..gpu() }))[0], Level::Warning);
    let f = Found { gpu: Err("DXGI: E_FAIL".into()), ..found(gpu()) };
    assert_eq!(checks(&f)[0].level, Level::Error);
}

#[test]
fn checks_round_trip_through_the_report() {
    let c = checks(&Found { dxc: Err("x".into()), ..found(gpu()) });
    let json = serde_json::to_string(&c).unwrap();
    assert!(json.contains("\"level\":\"error\""), "{json}");
    assert_eq!(serde_json::from_str::<Vec<Check>>(&json).unwrap(), c);
}

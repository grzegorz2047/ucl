#![cfg(feature = "t-recomp")]
use super::*;

#[test]
fn versions_parse_and_compare_as_numbers() {
    assert_eq!(parse_version("10.0.26100.0"), Some([10, 0, 26100, 0]));
    assert_eq!(parse_version("1.9.2602.17"), Some([1, 9, 2602, 17]));
    assert_eq!(parse_version("1.8"), Some([1, 8, 0, 0]));
    for bad in ["", "x64", "1.8.", "1.x", "1.2.3.4.5", "-1.0"] {
        assert_eq!(parse_version(bad), None, "{bad:?}");
    }
    assert!(parse_version("10.0.100000.0") > parse_version("10.0.26100.0"));
    assert!(parse_version("1.10") > parse_version("1.9.2602.17"));
}

#[test]
fn the_sdk_with_the_newest_dxc_is_tried_first() {
    let sdk = |name: &str, dxc: Option<[u32; 4]>| (name.to_string(), dxc);
    let order = order_sdk_folders(vec![
        sdk("arm64", None),
        sdk("10.0.19041.0", Some([10, 0, 19041, 5609])), // DXC 1.5 under Windows' own number
        sdk("10.0.22621.0", Some([1, 6, 2112, 16])),
        sdk("10.0.26100.0", Some([1, 7, 2308, 16])),
        sdk("10.0.100000.0", Some([1, 7, 2308, 16])), // sorts below 10.0.2… as a name
        sdk("10.0.22000.0", Some([1, 8, 2505, 32])), // a newer DXC copied into an older SDK
        sdk("10.0.17134.0", None),
        sdk("x64", None),
    ]);
    assert_eq!(order, ["10.0.22000.0", "10.0.100000.0", "10.0.26100.0", "10.0.22621.0", "10.0.19041.0", "10.0.17134.0", "x64", "arm64"]);
}

#[test]
fn dxc_below_1_8_is_outdated() {
    let lib = |major, minor, file: &str| Library { major, minor, file_version: file.into(), commit: String::new() };
    let outdated = |l: Library| Toolchain { dir: r"C:\dxc".into(), dxcompiler: l, dxil: Library::default() }.outdated();
    // the four compilers of the note in the pull request, as they answer
    assert!(outdated(lib(1, 7, "1.7.2308.16")));
    assert!(outdated(lib(1, 5, "10.0.19041.5609")));
    assert!(!outdated(lib(1, 9, "1.8.2505.32")), "the release counts, not the DXIL version it knows");
    assert!(!outdated(lib(1, 9, "1.9.2602.17")));
    assert!(outdated(lib(1, 9, "1.7.2308.16")));
    // a file that says nothing of the release: what the library says; neither: no verdict
    assert!(outdated(lib(1, 6, "")));
    assert!(!outdated(lib(1, 10, "")));
    assert!(!outdated(lib(2, 0, "101.0.1.2")));
    assert!(outdated(lib(0, 0, "1.6.2112.16")));
    assert!(!outdated(lib(0, 0, "10.0.19041.5609")));
    assert!(!outdated(lib(0, 0, "")));
    assert!(!Toolchain::default().outdated());

    assert_eq!(lib(1, 9, "1.8.2505.32").to_string(), "1.8.2505.32");
    assert_eq!(lib(1, 5, "10.0.19041.5609").to_string(), "1.5 (file 10.0.19041.5609)");
    assert_eq!(lib(1, 7, "101.7.2308.24").to_string(), "1.7 (file 101.7.2308.24)");
    assert_eq!(Library { commit: "21d28f72".into(), ..lib(1, 9, "1.9.2602.17") }.to_string(), "1.9.2602.17 (21d28f72)");
    assert_eq!(lib(1, 9, "").to_string(), "1.9");
    assert_eq!(lib(0, 0, "10.0.1.2").to_string(), "(file 10.0.1.2)");
}

#[test]
fn a_source_compiled_at_o0_has_no_debug_noops() {
    if location().is_err() {
        crate::gpu::recomp::runner::skip_test("no DXC");
        return;
    }
    let src = "RWByteAddressBuffer m : register(u0);\n[numthreads(1, 1, 1)] void main() { uint a = m.Load(0); uint b = a + 1u; m.Store(4, b); }\n";
    let padded = format!("{src}{}", " ".repeat(8 * 1024 * 1024));
    let with_noops = compile(src, "main", "cs_6_6", &["-O0"]).unwrap();
    let without = compile(src, "main", "cs_6_6", &["-O0", "-opt-disable", "debug-nops"]).unwrap();
    if without.len() == with_noops.len() {
        println!("this DXC has no debug-nops switch");
        return;
    }
    assert_eq!(compile(&padded, "main", "cs_6_6", &[]).unwrap().len(), without.len());
}

/// The DXC of this PC, when it has one: what `report.json` says of it.
#[test]
fn the_loaded_dxc_is_identified() {
    let Ok(dir) = location() else {
        crate::gpu::recomp::runner::skip_test("no DXC");
        return;
    };
    let t = toolchain();
    assert_eq!(Path::new(&t.dir), dir);
    let major = t.dxcompiler.major;
    assert!(major >= 1, "IDxcVersionInfo of dxcompiler.dll: {t:?}");
    assert!(!t.dxcompiler.file_version.is_empty(), "{t:?}");
    assert_eq!(Some(t.outdated()), t.dxcompiler.version().map(|v| v < RECOMMENDED));
    if dir.join("dxil.dll").is_file() {
        assert!(t.dxil.version().is_some(), "{t:?}");
    }
    // as the `dxc` of a report, and a report from before the field reads as "not loaded"
    let report = crate::report::Report { dxc: t.clone(), ..Default::default() };
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["dxc"]["dir"], t.dir);
    assert_eq!(json["dxc"]["dxcompiler"]["major"], major);
    let mut old = json.clone();
    old.as_object_mut().unwrap().remove("dxc");
    assert_eq!(serde_json::from_value::<crate::report::Report>(old).unwrap().dxc, Toolchain::default());
    println!("DXC: dxcompiler {}, dxil {}, from {}", t.dxcompiler, t.dxil, t.dir);
}

#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn default_roundtrips_through_toml() {
    let c = Config::default();
    let s = toml::to_string_pretty(&c).unwrap();
    let back: Config = toml::from_str(&s).unwrap();
    assert_eq!(back.mounts.get("G:").map(String::as_str), Some("{game}"));
    assert_eq!(back.title_memory_mb, 0);
}

#[test]
fn partial_file_uses_defaults() {
    let c: Config = toml::from_str("device_type = \"lockhart\"\n").unwrap();
    assert!(c.is_series_s());
    assert_eq!(c.gamertag, "Player1");
    assert_eq!(c.raytracing, "auto");
}

#[test]
fn an_older_title_sees_the_series_s_as_an_xbox_one_s() {
    let types = |toml: &str| {
        let c: Config = toml::from_str(toml).unwrap();
        [c.console_type(false), c.console_type(true)]
    };
    assert_eq!(types(""), [6, 6]);
    assert_eq!(types("device_type = \"lockhart\""), [6, 2]);
    // as the library writes it
    assert_eq!(types("device_type = \"lockhart\"\nconsole_type_raw = 5"), [5, 2]);
    // the user's own value
    assert_eq!(types("device_type = \"lockhart\"\nconsole_type_raw = 3"), [3, 3]);
    assert_eq!(types("console_type_raw = 1"), [1, 1]);
}

#[test]
fn the_console_id_fits_the_console_id_buffer() {
    // XSystemConsoleIdBytes: the 38-character console id format plus its terminator
    assert_eq!(Config::default().console_id.len() + 1, 39);
    let dir = std::env::temp_dir().join(format!("ucl_cfg_console_id_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("ucl.toml");
    // an ucl.toml written with the old default gets the new one; a user's own id is kept
    std::fs::write(&path, format!("console_id = \"{OLD_CONSOLE_ID}\"\n")).unwrap();
    assert_eq!(Config::load_or_create(&path).unwrap().console_id, CONSOLE_ID);
    std::fs::write(&path, "console_id = \"12345678.12345678.12345678.12345678.12\"\n").unwrap();
    assert_eq!(Config::load_or_create(&path).unwrap().console_id, "12345678.12345678.12345678.12345678.12");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pls_drive_is_the_mount_onto_the_pls_folder() {
    let mut c = Config::default();
    assert_eq!(c.pls_drive().as_deref(), Some("S:\\"));
    // a user-moved drive (any spelling of the target) is followed
    c.mounts.remove("S:");
    assert_eq!(c.pls_drive(), None);
    c.mounts.insert("p:".into(), "{data}/PLS\\".into());
    assert_eq!(c.pls_drive().as_deref(), Some("P:\\"));
    // directory-style prefixes are not drives
    c.mounts.remove("p:");
    c.mounts.insert("PLS:".into(), PLS_MOUNT_TARGET.into());
    assert_eq!(c.pls_drive(), None);
}

#[test]
fn every_series_s_spelling_gets_the_series_s_memory() {
    let manifest = crate::manifest::Manifest {
        anaconda_memory: Some("Standard".into()),
        lockhart_memory: Some("Advanced".into()),
        ..Default::default()
    };
    // the spellings UCL_DEVICE_TYPE takes, in ucl.toml too
    for device in ["lockhart", "Series S", "series_s", "xss", "S", " lockhart "] {
        let mut c = Config { device_type: device.into(), ..Config::default() };
        c.resolve(Some(&manifest));
        assert_eq!((c.title_memory.as_str(), c.title_memory_mb), ("advanced", 8_192), "{device}");
    }
    for device in ["anaconda", "Series X", "xsx", "x"] {
        let mut c = Config { device_type: device.into(), ..Config::default() };
        c.resolve(Some(&manifest));
        assert_eq!((c.title_memory.as_str(), c.title_memory_mb), ("standard", 13_824), "{device}");
    }
    let mut c = Config::default();
    c.resolve(Some(&manifest));
    assert_eq!((c.title_memory.as_str(), c.title_memory_mb), ("standard", 13_824));
}

#[test]
fn title_memory_is_read_in_any_case() {
    let manifest = crate::manifest::Manifest { anaconda_memory: Some("Advanced".into()), ..Default::default() };
    for (setting, m) in [("Auto", Some(&manifest)), ("ADVANCED", None)] {
        let mut c = Config { title_memory: setting.into(), ..Config::default() };
        c.resolve(m);
        assert_eq!((c.title_memory.as_str(), c.uma_mb), ("advanced", 4095), "{setting}");
    }
}

#[test]
fn device_type_override_cascades_into_resolve() {
    let manifest = crate::manifest::Manifest {
        anaconda_memory: Some("Advanced".into()),
        lockhart_memory: Some("Standard".into()),
        ..Default::default()
    };
    let mut c = Config::default();
    assert_eq!(c.apply_device_type_override("lockhart"), Some("lockhart"));
    assert!(c.is_series_s());
    c.resolve(Some(&manifest));
    assert_eq!((c.title_memory.as_str(), c.title_memory_mb, c.uma_mb), ("standard", 8_192, 2048));

    for (raw, expected) in [
        ("Series S", Some("lockhart")),
        ("xss", Some("lockhart")),
        ("S", Some("lockhart")),
        ("anaconda", Some("anaconda")),
        ("Series X", Some("anaconda")),
        ("xsx", Some("anaconda")),
        ("X", Some("anaconda")),
        ("unknown", None),
        ("", None),
    ] {
        assert_eq!(parse_device_type(raw), expected, "{raw}");
    }
}

/// The Series S profile changes the title memory budget only: unified memory (`uma_mb`, the
/// window plan's size) is the memory mode's, the same as a Series X run's in that mode.
#[test]
fn the_series_s_budget_leaves_unified_memory_as_it_is() {
    let manifest = crate::manifest::Manifest {
        anaconda_memory: Some("Advanced".into()),
        lockhart_memory: Some("Advanced".into()),
        ..Default::default()
    };
    let resolved = |device: &str| {
        let mut c = Config { device_type: device.into(), ..Config::default() };
        c.resolve(Some(&manifest));
        (c.title_memory_mb, c.uma_mb)
    };
    assert_eq!(resolved("anaconda"), (13_824, 4095));
    assert_eq!(resolved("lockhart"), (8_192, 4095));
}

#[test]
fn raytracing_tier_parsing() {
    assert_eq!(parse_raytracing_tier("auto"), None);
    assert_eq!(parse_raytracing_tier(""), None);
    assert_eq!(parse_raytracing_tier("off"), Some(0));
    assert_eq!(parse_raytracing_tier("none"), Some(0));
    assert_eq!(parse_raytracing_tier("0"), Some(0));
    assert_eq!(parse_raytracing_tier("tier1_0"), Some(10));
    assert_eq!(parse_raytracing_tier("1.0"), Some(10));
    assert_eq!(parse_raytracing_tier("10"), Some(10));
    assert_eq!(parse_raytracing_tier("tier1_1"), Some(11));
    assert_eq!(parse_raytracing_tier("1.1"), Some(11));
    assert_eq!(parse_raytracing_tier("11"), Some(11));
}

#[test]
fn config_env_table_roundtrips_and_omits_when_empty() {
    let default_toml = toml::to_string_pretty(&Config::default()).unwrap();
    assert!(!default_toml.contains("[env]"), "empty [env] should be omitted:\n{default_toml}");

    let parsed: Config = toml::from_str(
        "[env]\nUCL_SPARSE_COMPACT = \"1\"\nUCL_VRAM_POOL_COMPACT = \"1\"\n",
    )
    .unwrap();
    assert_eq!(parsed.env.len(), 2);
    assert_eq!(parsed.env.get("UCL_SPARSE_COMPACT").map(String::as_str), Some("1"));
    assert_eq!(parsed.env.get("UCL_VRAM_POOL_COMPACT").map(String::as_str), Some("1"));
}

#[test]
fn config_env_allowlist_and_host_precedence() {
    for ok in [
        "UCL_SPARSE_COMPACT",
        "UCL_PSO_PRELOAD_CAP",
        "UCL_DMEM_IDLE_TRIM",
        "UCL_X64_COMPACT_LDS",
    ] {
        assert!(is_allowed_config_env_key(ok), "expected allowed: {ok}");
    }
    for bad in [
        "",
        "UCL_",
        "PATH",
        "VKD3D_DEBUG",
        "PW_LOG",
        "ucl_sparse_compact",
        "UCL_BAD-KEY",
        "UCL_BAD KEY",
    ] {
        assert!(!is_allowed_config_env_key(bad), "expected rejected: {bad}");
    }

    let mut entries = BTreeMap::new();
    entries.insert("UCL_ALREADY_SET".into(), "0".into());
    entries.insert("UCL_SPARSE_COMPACT".into(), " 1 ".into());
    entries.insert("UCL_PSO_PRELOAD_CAP".into(), "256".into());
    entries.insert("PATH".into(), "bad".into());
    entries.insert("VKD3D_DEBUG".into(), "trace".into());

    let mut calls = Vec::new();
    let (applied, rejected) = apply_config_env_entries(
        &entries,
        |k| k == "UCL_ALREADY_SET",
        |k, v| calls.push((k.to_string(), v.to_string())),
    );
    assert_eq!(applied, vec!["UCL_PSO_PRELOAD_CAP", "UCL_SPARSE_COMPACT"]);
    assert_eq!(rejected, vec!["PATH", "VKD3D_DEBUG"]);
    assert_eq!(
        calls,
        vec![
            ("UCL_PSO_PRELOAD_CAP".to_string(), "256".to_string()),
            ("UCL_SPARSE_COMPACT".to_string(), "1".to_string()),
        ]
    );
}

#[test]
fn patch_helpers_parse_rva_hex_bytes_toml_and_command_line() {
    assert_eq!(parse_rva("0x1234"), Some(0x1234));
    assert_eq!(parse_rva(" 0X1_0000 "), Some(0x1_0000));
    assert_eq!(parse_rva("4096"), Some(4096));
    assert_eq!(parse_rva("0x"), None);
    assert_eq!(parse_rva("0x+10"), None);
    assert_eq!(parse_rva("nope"), None);

    assert_eq!(parse_hex_bytes("90 90 0xC3"), Some(vec![0x90, 0x90, 0xC3]));
    assert_eq!(parse_hex_bytes("AABB_CCDD"), Some(vec![0xAA, 0xBB, 0xCC, 0xDD]));
    assert_eq!(parse_hex_bytes("0x1, 0x2"), None); // odd nibble length
    assert_eq!(parse_hex_bytes("   "), None);
    assert_eq!(parse_hex_bytes("ZZ"), None);

    let default_toml = toml::to_string_pretty(&Config::default()).unwrap();
    assert!(!default_toml.contains("patches"), "empty patches should be omitted:\n{default_toml}");
    assert!(!default_toml.contains("args ="), "empty args should be omitted:\n{default_toml}");

    let pf: PatchFile = toml::from_str(
        "args = [\"-lowmem\", \"--preset=perf\"]\n\
         [[patches]]\n\
         name = \"Sample patch\"\n\
         rva = \"0x1000\"\n\
         expect = \"AA BB\"\n\
         replace = \"CC DD\"\n",
    )
    .unwrap();
    assert_eq!(pf.args, vec!["-lowmem", "--preset=perf"]);
    assert_eq!(pf.patches.len(), 1);
    assert!(pf.patches[0].enabled);
    assert!(pf.patches[0].module.is_empty());

    let cmd = format_command_line(
        Path::new(r"G:\app.exe"),
        &[
            "-flag".into(),
            "".into(),
            "two words".into(),
            "a\"b".into(),
            r"C:\dir with space\".into(),
        ],
    );
    assert_eq!(cmd, r#""G:\app.exe" -flag "" "two words" "a\"b" "C:\dir with space\\""#);
    assert_eq!(
        append_command_line(r#""G:\app.exe" -orig"#, &["-extra".into()]),
        r#""G:\app.exe" -orig -extra"#
    );

    let missing = std::env::temp_dir().join(format!("ucl_missing_patches_{}.toml", std::process::id()));
    let _ = std::fs::remove_file(&missing);
    assert_eq!(load_patch_file(&missing).unwrap(), PatchFile::default());
}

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

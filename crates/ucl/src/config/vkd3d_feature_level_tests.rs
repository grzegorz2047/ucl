#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn default_has_no_vkd3d_feature_level() {
    assert!(Config::default().vkd3d_feature_level.is_empty());
}

#[test]
fn vkd3d_feature_level_is_read_from_ucl_toml() {
    let c: Config = toml::from_str("vkd3d_feature_level = \"12_0\"\n").unwrap();
    assert_eq!(c.vkd3d_feature_level, "12_0");
    // the other keys keep their defaults
    assert_eq!(c.raytracing, "auto");
    assert_eq!(c.gamertag, "Player1");
}

#[test]
fn ucl_toml_without_vkd3d_feature_level_still_parses() {
    let c: Config = toml::from_str("device_type = \"lockhart\"\ndirect_dxil = \"1\"\n").unwrap();
    assert_eq!(c.vkd3d_feature_level, "");
    assert_eq!(c.direct_dxil, "1");
    assert!(c.is_series_s());
}

#[test]
fn vkd3d_feature_level_is_kept_verbatim_by_the_config() {
    // trimming is host_main's job (host.rs), not the parser's
    let c: Config = toml::from_str("vkd3d_feature_level = \" 12_1 \"\n").unwrap();
    assert_eq!(c.vkd3d_feature_level, " 12_1 ");
}

#[test]
fn load_or_create_writes_reads_and_tolerates_a_missing_vkd3d_feature_level() {
    let dir = std::env::temp_dir().join(format!(
        "ucl_trinityxsx_cfg_load_or_create_vkd3d_feature_level_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("ucl.toml");
    // a missing file is created with the defaults, the new key among them
    assert_eq!(Config::load_or_create(&path).unwrap().vkd3d_feature_level, "");
    let written = std::fs::read_to_string(&path).unwrap();
    assert!(written.contains("vkd3d_feature_level"), "{written}");
    // a user's value is read back
    std::fs::write(&path, "vkd3d_feature_level = \"12_0\"\n").unwrap();
    assert_eq!(Config::load_or_create(&path).unwrap().vkd3d_feature_level, "12_0");
    // an ucl.toml written before the key existed loads with it empty
    std::fs::write(&path, "gamertag = \"P2\"\n").unwrap();
    let c = Config::load_or_create(&path).unwrap();
    assert_eq!((c.gamertag.as_str(), c.vkd3d_feature_level.as_str()), ("P2", ""));
    let _ = std::fs::remove_dir_all(&dir);
}

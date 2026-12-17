#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn reads_the_settings_ucl_uses() {
    let xml = r#"<Game configVersion="1">
  <PersistentLocalStorage>
    <SizeMB>2048</SizeMB>
  </PersistentLocalStorage>
  <VirtualMachine>
    <SMTEnabled>true</SMTEnabled>
    <XboxLockhartTitleMemory>Advanced</XboxLockhartTitleMemory>
    <XboxAnacondaTitleMemory>Advanced</XboxAnacondaTitleMemory>
  </VirtualMachine>
</Game>"#;
    let m = parse(xml);
    assert_eq!(m.pls_mb, Some(2048));
    assert_eq!((m.anaconda_memory.as_deref(), m.lockhart_memory.as_deref()), (Some("Advanced"), Some("Advanced")));
    assert_eq!(parse("<Game/>"), Manifest::default());
}

#[test]
fn commented_out_settings_are_not_read() {
    let dir = std::env::temp_dir().join(format!("ucl_manifest_comments_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let xml = r#"<Game configVersion="1">
  <!-- <PersistentLocalStorage><SizeMB>4096</SizeMB></PersistentLocalStorage> -->
  <PersistentLocalStorage><SizeMB>1024</SizeMB></PersistentLocalStorage>
  <VirtualMachine>
    <!--<XboxAnacondaTitleMemory>Advanced</XboxAnacondaTitleMemory>-->
  </VirtualMachine>
</Game>"#;
    let want = Manifest { pls_mb: Some(1024), ..Default::default() };
    std::fs::write(dir.join("MicrosoftGame.config"), xml).unwrap();
    assert_eq!(load(&dir), Some(want.clone()));
    // UTF-16 big-endian, as the launcher reads it too
    let mut raw = vec![0xFE, 0xFF];
    raw.extend(xml.encode_utf16().flat_map(u16::to_be_bytes));
    std::fs::write(dir.join("MicrosoftGame.config"), raw).unwrap();
    assert_eq!(load(&dir), Some(want));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn does_not_take_storage_size_from_another_section() {
    let xml = r#"<Game>
  <PersistentLocalStorage></PersistentLocalStorage>
  <Other><SizeMB>512</SizeMB></Other>
</Game>"#;
    assert_eq!(parse(xml).pls_mb, None);
}

#[test]
fn parses_declared_resources_languages_with_comments_and_utf16() {
    let xml = r#"<Game configVersion="1">
  <Other><Resource Language="xx-XX"/></Other>
  <Resources>
    <!-- <Resource Language="de-DE"/> -->
    <Resource Language="en-US"/>
    <Resource Scale="100"/>
    <Resource Language="fr-FR" />
    <Resource Language="   "/>
    <Resource Language="ja-JP"></Resource>
  </Resources>
</Game>"#;
    assert_eq!(parse(xml).languages, vec!["de-DE", "en-US", "fr-FR", "ja-JP"]);

    let dir = std::env::temp_dir().join(format!("ucl_manifest_langs_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("MicrosoftGame.Config"), xml).unwrap();
    assert_eq!(load(&dir).unwrap().languages, vec!["en-US", "fr-FR", "ja-JP"]);

    // UTF-16 LE with BOM
    let mut raw = vec![0xFF, 0xFE];
    raw.extend(xml.encode_utf16().flat_map(u16::to_le_bytes));
    std::fs::write(dir.join("MicrosoftGame.Config"), raw).unwrap();
    assert_eq!(load(&dir).unwrap().languages, vec!["en-US", "fr-FR", "ja-JP"]);

    let _ = std::fs::remove_dir_all(&dir);
}

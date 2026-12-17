#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn microsoft_game_config_parsing() {
    let xml = r#"<?xml version="1.0"?><Game configVersion="1"><Identity Name="Contoso.Game" Publisher="CN=X" Version="1.0.0.0"/>
            <ExecutableList><Executable Name="game_scarlett.exe" TargetDeviceFamily="Scarlett" Id="Game"/></ExecutableList></Game>"#;
    assert_eq!(xml_attr(xml, "Identity", "Name").as_deref(), Some("Contoso.Game"));
    assert_eq!(xml_attr(xml, "Executable", "Name").as_deref(), Some("game_scarlett.exe"));
}

#[test]
fn several_executables_in_config() {
    let xml = r#"<ExecutableList><Executable Name="Bin\game.exe" Id="Game"/><Executable Name="tool.exe" Id="T"/></ExecutableList>
            <ShellVisuals DefaultDisplayName="X" Name="no"/>"#;
    assert_eq!(xml_attrs(xml, "Executable", "Name"), vec!["Bin\\game.exe".to_string(), "tool.exe".to_string()]);
    assert_eq!(xml_attr(xml, "ShellVisuals", "Name").as_deref(), Some("no"), "DisplayName= must not match Name=");
}

#[test]
fn attribute_values_have_their_character_references_replaced() {
    assert_eq!(xml_unescape("Tom &amp; Jerry&apos;s &lt;&quot;x&quot;&gt;"), "Tom & Jerry's <\"x\">");
    assert_eq!(xml_unescape("It&#39;s &#x2122;"), "It's \u{2122}");
    // not a reference: kept as written
    assert_eq!(xml_unescape("A & B &nbsp; &#xZZ; &"), "A & B &nbsp; &#xZZ; &");
    let xml = r#"<ExecutableList><Executable Name="Q&amp;A.exe" Id="Game"/></ExecutableList>"#;
    assert_eq!(xml_attrs(xml, "Executable", "Name"), ["Q&A.exe"]);
}

#[test]
fn display_name_is_the_shell_name_unless_it_is_a_resource() {
    let dir = TempDir::new("display_name");
    let config = |name: &str| std::fs::write(dir.0.join("MicrosoftGame.config"), format!(r#"<Game><Identity Name="Contoso.Test"/><ShellVisuals DefaultDisplayName="{name}" Square44x44Logo="a.png"/></Game>"#)).unwrap();
    config("Contoso Preview");
    assert_eq!(display_name(&dir.0).as_deref(), Some("Contoso Preview"));
    config("Salt &amp; Pepper: Second Helping");
    assert_eq!(display_name(&dir.0).as_deref(), Some("Salt & Pepper: Second Helping"));
    config("ms-resource:AppName");
    assert_eq!(display_name(&dir.0), None);
    std::fs::remove_file(dir.0.join("MicrosoftGame.config")).unwrap();
    assert_eq!(display_name(&dir.0), None);
}

#[test]
fn commented_out_entries_are_not_the_games() {
    let dir = TempDir::new("config_comments");
    std::fs::write(dir.0.join("old.exe"), b"MZ").unwrap();
    std::fs::write(dir.0.join("game.exe"), b"MZ").unwrap();
    let xml = r#"<Game>
  <!-- <Identity Name="Contoso.Old"/> -->
  <Identity Name="Contoso.Test"/>
  <ExecutableList>
    <!--<Executable Name="old.exe" Id="Game"/>-->
    <Executable Name="game.exe" Id="Game"/>
  </ExecutableList>
  <ShellVisuals DefaultDisplayName="Contoso Game"/>
  <!-- <ShellVisuals DefaultDisplayName="Old Name"/>
</Game>"#;
    std::fs::write(dir.0.join("MicrosoftGame.config"), xml).unwrap();
    assert_eq!(read_game_config(&dir.0), (vec!["game.exe".into()], Some("Contoso.Test".into())));
    assert_eq!(pick_exe(&dir.0).unwrap(), dir.0.join("game.exe"));
    assert_eq!(display_name(&dir.0).as_deref(), Some("Contoso Game"));
    assert_eq!(without_comments("a<!--b-->c<!--d-->e<!--f"), "ace");
}

#[test]
fn game_config_accepts_bom_marked_utf16_and_rejects_malformed_text() {
    let dir = TempDir::new("utf16_config");
    let xml = r#"<Game><Identity Name="Contoso.Test"/><Executable Name="Bin\game.exe"/></Game>"#;
    for (bom, bytes) in [
        ([0xFF, 0xFE], xml.encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<_>>()),
        ([0xFE, 0xFF], xml.encode_utf16().flat_map(u16::to_be_bytes).collect::<Vec<_>>()),
    ] {
        let mut raw = bom.to_vec();
        raw.extend(bytes);
        let decoded = decode_game_config(&raw).unwrap();
        assert_eq!(xml_attr(&decoded, "Executable", "Name").as_deref(), Some(r"Bin\game.exe"));
        assert_eq!(xml_attr(&decoded, "Identity", "Name").as_deref(), Some("Contoso.Test"));
        std::fs::write(dir.0.join("MicrosoftGame.config"), &raw).unwrap();
        assert_eq!(read_game_config(&dir.0), (vec![r"Bin\game.exe".into()], Some("Contoso.Test".into())));
    }
    assert!(decode_game_config(&[0xFF, 0xFE, b'<']).is_none());
    assert!(decode_game_config(&[0xFF, 0xFE, 0x00, 0xD8]).is_none());
    assert!(decode_game_config(&[0xFF, 0xFF]).is_none());
    std::fs::write(dir.0.join("MicrosoftGame.config"), [0xFF, 0xFE, b'<']).unwrap();
    assert_eq!(read_game_config(&dir.0), (Vec::new(), None));
}

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> TempDir {
        let p = std::env::temp_dir().join(format!("ucl_launcher_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn never_picks_ucl_itself() {
    let d = TempDir::new("self");
    let me = std::env::current_exe().unwrap();
    std::fs::copy(&me, d.0.join("ucl.exe")).unwrap();
    std::fs::copy(&me, d.0.join("renamed_copy.exe")).unwrap(); // byte-identical copy of UCL
    let e = resolve_target(&d.0).unwrap_err();
    assert!(e.contains("ucl.exe") && e.contains("UCL itself"), "{e}");
    assert!(resolve_target(&d.0.join("ucl.exe")).unwrap_err().contains("UCL itself"));
    // a real game exe next to it wins
    std::fs::write(d.0.join("game.exe"), b"MZ not really a game").unwrap();
    let (_, exe, _) = resolve_target(&d.0).unwrap();
    assert_eq!(exe.file_name().unwrap(), "game.exe");
}

#[test]
fn finds_exe_in_subfolder_and_via_config() {
    let d = TempDir::new("sub");
    std::fs::create_dir_all(d.0.join("Bin")).unwrap();
    std::fs::write(d.0.join("Bin").join("game.exe"), b"MZ").unwrap();
    let (_, exe, _) = resolve_target(&d.0).unwrap();
    assert!(exe.ends_with("Bin\\game.exe"), "{exe:?}");
    std::fs::write(
        d.0.join("MicrosoftGame.config"),
        r#"<Game><Identity Name="Contoso.Test"/><ExecutableList><Executable Name="Bin\missing.exe"/></ExecutableList></Game>"#,
    )
    .unwrap();
    let e = resolve_target(&d.0).unwrap_err();
    assert!(e.contains("missing.exe"), "{e}");
}

#[test]
fn console_detection() {
    // a plain Windows binary imports no console DLLs
    let me = std::env::current_exe().unwrap();
    assert_eq!(crate::inspect::console_imports(&me), Some(vec![]));
    let sys = std::path::PathBuf::from(std::env::var("SystemRoot").unwrap_or("C:\\Windows".into())).join("System32\\notepad.exe");
    assert_eq!(crate::inspect::console_imports(&sys), Some(vec![]));
    let d = TempDir::new("pe");
    std::fs::write(d.0.join("junk.exe"), b"not a PE").unwrap();
    assert_eq!(crate::inspect::console_imports(&d.0.join("junk.exe")), None);
}

#[test]
fn command_line_quoting() {
    assert_eq!(quote("plain"), "plain");
    assert_eq!(quote("C:\\Games\\My Game\\a.exe"), "\"C:\\Games\\My Game\\a.exe\"");
    assert_eq!(quote("say \"hi\""), "\"say \\\"hi\\\"\"");
    assert_eq!(quote(""), "\"\"");
}

#[test]
fn cpu_feature_detection_identifies_missing_features() {
    let all_present = check_cpu_features(|_| true);
    assert!(all_present.is_empty());

    let none_present = check_cpu_features(|_| false);
    assert_eq!(
        none_present,
        vec!["SSE4.2", "POPCNT", "AVX", "AVX2", "FMA", "F16C", "BMI1", "BMI2", "LZCNT", "MOVBE"]
    );

    let missing_avx2 = check_cpu_features(|f| f != "avx2");
    assert_eq!(missing_avx2, vec!["AVX2"]);

    let missing_fma = check_cpu_features(|f| f != "fma");
    assert_eq!(missing_fma, vec!["FMA"]);

    let missing_bmi = check_cpu_features(|f| f != "bmi1" && f != "bmi2");
    assert_eq!(missing_bmi, vec!["BMI1", "BMI2"]);

    let missing_zen2_subset = check_cpu_features(|f| {
        !["avx2", "fma", "bmi1", "bmi2", "popcnt", "sse4.2", "lzcnt"].contains(&f)
    });
    assert_eq!(
        missing_zen2_subset,
        vec!["SSE4.2", "POPCNT", "AVX2", "FMA", "BMI1", "BMI2", "LZCNT"]
    );
}

#[test]
fn missing_cpu_message_format() {
    let msg = format_missing_cpu_message(&["AVX2", "FMA", "BMI1", "BMI2", "POPCNT", "SSE4.2", "LZCNT"]);
    assert!(msg.contains("this CPU lacks AVX2, FMA, BMI1, BMI2, POPCNT, SSE4.2, LZCNT"));
    assert!(msg.contains("Zen 2 CPU"));
    assert!(msg.contains("UCL_SKIP_CPU_CHECK=1"));
}

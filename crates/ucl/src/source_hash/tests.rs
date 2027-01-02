#![cfg(feature = "t-core-host")]
use super::{
    add, add_code, add_source, code_of, direct_sources, quoted_switches, token, Tok, PER_LANE_SOURCES,
    PREPARATION_LAYOUT_SOURCES, TRANSLATOR_SOURCES,
};

fn hash(f: fn(&mut u64, &[u8]), text: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    f(&mut h, text);
    h
}

fn code(text: &str) -> String {
    String::from_utf8(code_of(text.as_bytes())).unwrap()
}

#[test]
fn a_source_hashes_the_same_with_crlf_and_lf_line_endings() {
    let lf = b"fn a() {\n    b();\n}\n";
    let crlf = b"fn a() {\r\n    b();\r\n}\r\n";
    assert_eq!(hash(add_source, crlf), hash(add_source, lf));
    // an LF file keeps the identity it had before
    assert_eq!(hash(add_source, lf), hash(add, lf));
}

#[test]
fn other_carriage_returns_and_other_text_still_count() {
    let lf = b"let s = \"a\";\n";
    assert_ne!(hash(add_source, b"let s = \"a\r\";\n"), hash(add_source, lf));
    assert_ne!(hash(add_source, b"let s = \"b\";\n"), hash(add_source, lf));
    assert_ne!(hash(add_source, b"a\r\r\nb"), hash(add_source, b"a\nb"));
    // only the CR right before an LF goes
    assert_eq!(hash(add_source, b"a\r\r\nb"), hash(add, b"a\r\nb"));
}

#[test]
fn comments_and_layout_do_not_count() {
    let plain = "fn a(x: u32) -> u32 {\n    x + 1\n}\n";
    for text in [
        "// a line comment\nfn a(x: u32) -> u32 {\n    x + 1 // why\n}\n",
        "//! inner doc\n/// outer doc\nfn a(x: u32) -> u32 {\n    x + 1\n}\n",
        "fn a(x: u32) -> u32 { /* block */ x + 1 }",
        "fn a(x: u32) -> u32 {\n    /* outer /* nested */ still outer */\n    x + 1\n}\n",
        "/** doc block */\nfn a(x: u32)\n    -> u32\n{\n\n\n    x + 1\n}\n",
        "fn a(x: u32) -> u32 {\r\n    x + 1\r\n}\r\n",
        "\t fn a(x: u32) -> u32 {\n        x + 1\n}   \n\n",
    ] {
        assert_eq!(code(text), code(plain), "{text:?}");
        assert_eq!(hash(add_code, text.as_bytes()), hash(add_code, plain.as_bytes()), "{text:?}");
    }
    assert_eq!(code(plain), "fn a(x: u32) -> u32 { x + 1 }");
}

#[test]
fn code_still_counts() {
    let plain = "fn a(x: u32) -> u32 { x + 1 }";
    for text in [
        "fn a(x: u32) -> u32 { x + 2 }",
        "fn a(x: u32) -> u32 { x - 1 }",
        "fn b(x: u32) -> u32 { x + 1 }",
        // only runs of whitespace collapse: spacing beside punctuation still counts
        "fn a(x: u32) -> u32 { x+1 }",
    ] {
        assert_ne!(hash(add_code, text.as_bytes()), hash(add_code, plain.as_bytes()), "{text:?}");
    }
    assert_ne!(code("let ab = 1;"), code("let a/* */b = 1;"));
    assert_eq!(code("let a/* */b = 1;"), code("let a b = 1;"));
}

#[test]
fn literals_keep_every_byte() {
    // comment and whitespace look-alikes inside literals are text
    assert_eq!(code("let s = \"a // b  /* c */\";"), "let s = \"a // b  /* c */\";");
    assert_ne!(code("let s = \"a  b\";"), code("let s = \"a b\";"));
    assert_ne!(code("let s = \"a // b\";"), code("let s = \"a \";"));
    // an escaped quote does not end the string
    assert_eq!(code("let s = \"a\\\" // b\"; // c"), "let s = \"a\\\" // b\";");
    // raw strings end at a quote and their own hashes
    assert_eq!(code("let s = r#\"a \" // b\"#; // c"), "let s = r#\"a \" // b\"#;");
    assert_eq!(code("let s = br\"/* x\"; // c"), "let s = br\"/* x\";");
    // a character literal of a quote does not start a string, nor a slash a comment
    assert_eq!(code("let q = '\"'; // c\nlet t = \"//\";"), "let q = '\"'; let t = \"//\";");
    assert_eq!(code("let c = '/'; let d = '\\''; // c"), "let c = '/'; let d = '\\'';");
    assert_eq!(code("let e = 'é'; // c"), "let e = 'é';");
    assert_eq!(code("let b = b'\"'; // c"), "let b = b'\"';");
    // an escaped quote or backslash in a character literal does not end it, so a string or a
    // comment marker after it is read as what it is: without that, the '"' below would open a
    // string, the "//" in the real string would start a comment, and the code after it would not
    // count
    let a = "let q = '\\\"'; let s = \"// x\"; f();";
    let b = "let q = '\\\"'; let s = \"// x\"; g();";
    assert_eq!(code(a), a);
    assert_ne!(hash(add_code, a.as_bytes()), hash(add_code, b.as_bytes()));
    let a = "let q = '\\\\'; let s = \"/* x\"; f(); // */";
    let b = "let q = '\\\\'; let s = \"/* x\"; g(); // */";
    assert_eq!(code(a), "let q = '\\\\'; let s = \"/* x\"; f();");
    assert_ne!(hash(add_code, a.as_bytes()), hash(add_code, b.as_bytes()));
    // a lifetime is not a character literal
    assert_eq!(code("fn f<'a>(x: &'a str) -> &'a str { x } // \"c\""), "fn f<'a>(x: &'a str) -> &'a str { x }");
    // CRLF inside a literal is LF, as rustc reads it
    assert_eq!(code("let s = \"a\r\nb\";"), code("let s = \"a\nb\";"));
}

#[test]
fn test_modules_do_not_count() {
    let plain = "fn a() {}\nfn b() {}\n";
    for text in [
        "fn a() {}\n#[cfg(test)]\nmod tests;\nfn b() {}\n",
        "fn a() {}\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn t() { assert_eq!(a(), ()); }\n}\nfn b() {}\n",
        "fn a() {}\n#[cfg(test)]\npub(crate) mod tests {\n    fn t() { let s = \"}\"; let c = '}'; /* } */ }\n}\nfn b() {}\n",
        "fn a() {}\n#[cfg(test)] // the unit tests\npub mod tests { mod inner { fn x() {} } }\nfn b() {}\n",
    ] {
        assert_eq!(code(text), code(plain), "{text:?}");
    }
    // an edit inside a test module keeps the identity, one after it does not
    let with = "fn a() {}\n#[cfg(test)]\nmod tests { fn t() { 1; } }\nfn b() {}\n";
    let edited = "fn a() {}\n#[cfg(test)]\nmod tests { fn t() { 2; } }\nfn b() {}\n";
    let after = "fn a() {}\n#[cfg(test)]\nmod tests { fn t() { 1; } }\nfn c() {}\n";
    assert_eq!(hash(add_code, with.as_bytes()), hash(add_code, edited.as_bytes()));
    assert_ne!(hash(add_code, with.as_bytes()), hash(add_code, after.as_bytes()));
}

#[test]
fn a_test_module_after_another_attribute_stays() {
    // stripped, the module would leave the attribute before it to the next item
    let with = "#[cfg(feature = \"x\")]
#[cfg(test)]
mod t {}
fn b() {}
";
    let moved = "#[cfg(feature = \"x\")]
fn b() {}
";
    assert_ne!(hash(add_code, with.as_bytes()), hash(add_code, moved.as_bytes()));
    assert_eq!(code(with), "#[cfg(feature = \"x\")] #[cfg(test)] mod t {} fn b() {}");
    for before in ["#[inline]", "#[cfg_attr(test, allow(dead_code))]", "#![allow(unused)]", "#[a] // why
/* and */"] {
        let text = format!("{before}
#[cfg(test)]
mod t {{}}
fn b() {{}}
");
        assert!(code(&text).contains("mod t {}"), "{text:?}");
    }
    // a doc comment is no attribute here: it goes with every other comment
    assert_eq!(code("/// doc
#[cfg(test)]
mod t {}
fn b() {}
"), "fn b() {}");
    // an item between them ends the attribute's reach
    assert_eq!(code("#[inline]
fn a() {}
#[cfg(test)]
mod t {}
fn b() {}
"), "#[inline] fn a() {} fn b() {}");
}

#[test]
fn other_test_only_code_still_counts() {
    // only a module under exactly #[cfg(test)] goes: other items, and modules under other
    // attributes too, may change what a test build translates, so they stay
    for text in [
        "#[cfg(test)]\nfn helper() {}\nfn a() {}\n",
        "#[cfg(test)]\nthread_local! { static T: u32 = 0; }\nfn a() {}\n",
        "#[cfg(not(test))]\nmod real {}\nfn a() {}\n",
        "#[cfg(test)]\n#[allow(dead_code)]\nmod tests {}\nfn a() {}\n",
        "fn f() { #[cfg(test)] let x = 1; }\nfn a() {}\n",
    ] {
        assert_ne!(code(text), code("fn a() {}\n"), "{text:?}");
    }
    assert_eq!(code("#[cfg(test)]\nfn helper() {}"), "#[cfg(test)] fn helper() {}");
}

#[test]
fn unfinished_text_ends_without_a_panic() {
    for text in ["\"open", "r#\"open", "/* open", "'", "#[cfg(test)]", "#[cfg(test)] mod t {", "#[cfg(test)] pub(", "a //"] {
        code_of(text.as_bytes());
    }
}

/// Every file the translators' identities are made of, from the lists `build.rs` hashes: its code
/// reads back the same, has no comment left and pairs its brackets (an error in the lexer would
/// drop code or keep comments).
#[test]
fn the_hashed_sources_lex_cleanly() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files: Vec<std::path::PathBuf> =
        [TRANSLATOR_SOURCES, PER_LANE_SOURCES, PREPARATION_LAYOUT_SOURCES].concat().iter().map(|f| root.join(f)).collect();
    for required in [
        "src/hle/d3d12x/real/compute_pso.rs",
        "src/hle/d3d12x/real/driver_cache.rs",
        "src/hle/d3d12x/real/driver_blobs.rs",
        "src/hle/d3d12x/real/graphics_pso.rs",
        "src/hle/d3d12x/real/graphics_stream.rs",
        "src/hle/d3d12x/real/owned_desc.rs",
        "src/hle/d3d12x/real/preparation.rs",
        "src/hle/d3d12x/real/streams.rs",
        "src/hle/d3d12x/real/two_pass.rs",
        "src/shaders/local_pipeline_library.rs",
        "src/shaders/pipeline_builds.rs",
        "src/shaders/pipeline_library.rs",
    ] {
        assert!(
            PREPARATION_LAYOUT_SOURCES.contains(&required),
            "{required} must be hashed in PREPARATION_LAYOUT_SOURCES so changes invalidate .plib receipts"
        );
    }
    let listed = files.len();
    direct_sources(&root.join("src/gpu/dxil"), &mut files);
    assert!(files.len() > listed + 10, "the direct DXIL sources were not found");
    assert!(files.iter().any(|f| f.ends_with("module/opt.rs")), "the walk does not go into folders");
    assert!(!files.iter().any(|f| f.to_string_lossy().ends_with("tests.rs")), "test files are not hashed");
    for path in files {
        let text = std::fs::read(&path).unwrap();
        let once = code_of(&text);
        assert_eq!(code_of(&once), once, "{} does not read back the same", path.display());
        // no comment is left outside a literal, no whitespace but single spaces, and the brackets
        // outside literals pair up (a literal or comment read wrongly would swallow or show some)
        let (mut i, mut depth) = (0, [0i64; 3]);
        while i < once.len() {
            let (kind, end) = token(&once, i);
            if kind == Tok::Trivia {
                assert_eq!(&once[i..end], b" ", "{} keeps trivia at byte {i}", path.display());
            }
            if end == i + 1 {
                match once[i] {
                    b'(' => depth[0] += 1,
                    b')' => depth[0] -= 1,
                    b'[' => depth[1] += 1,
                    b']' => depth[1] -= 1,
                    b'{' => depth[2] += 1,
                    b'}' => depth[2] -= 1,
                    _ => {}
                }
                assert!(depth.iter().all(|&d| d >= 0), "{} closes a bracket it did not open at byte {i}", path.display());
            }
            i = end;
        }
        assert_eq!(depth, [0; 3], "{} leaves brackets open", path.display());
    }
}

/// Non-test `.rs` files under `src/gpu/recomp` that are intentionally NOT part of
/// `TRANSLATOR_SOURCES` or `PER_LANE_SOURCES` (cache/toolchain glue, direct-DXIL/offline helpers,
/// and bench/test harnesses). Any new production file created under `src/gpu/recomp/` (for example
/// by a module split) must either be hashed or explicitly justified here.
const NON_TRANSLATOR_RECOMP_SOURCES: &[&str] = &[
    "src/gpu/recomp/cfg.rs",
    "src/gpu/recomp/dxc.rs",
    "src/gpu/recomp/dxil/assemble.rs",
    "src/gpu/recomp/dxil/mod.rs",
    "src/gpu/recomp/mesh_dispatch.rs",
    "src/gpu/recomp/partition.rs",
    "src/gpu/recomp/ps_masks.rs",
    "src/gpu/recomp/pso.rs",
    "src/gpu/recomp/runner.rs",
];

fn walk_non_test_recomp_sources(root: &std::path::Path, dir: &std::path::Path, out: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).expect("list gpu/recomp sources") {
        let path = entry.expect("list gpu/recomp sources").path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if path.is_dir() {
            if name != "tests" {
                walk_non_test_recomp_sources(root, &path, out);
            }
        } else if name.ends_with(".rs") && !name.ends_with("tests.rs") {
            let rel = path.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
            out.push(rel);
        }
    }
}

/// Guards against future module splits under `src/gpu/recomp/` forgetting to register new
/// production submodules in `TRANSLATOR_SOURCES` or `PER_LANE_SOURCES`.
#[test]
fn every_recomp_source_is_accounted_for() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut found = Vec::new();
    walk_non_test_recomp_sources(root, &root.join("src/gpu/recomp"), &mut found);
    found.sort();

    let mut accounted = std::collections::BTreeSet::new();
    for (label, list) in [
        ("TRANSLATOR_SOURCES", TRANSLATOR_SOURCES),
        ("PER_LANE_SOURCES", PER_LANE_SOURCES),
        ("NON_TRANSLATOR_RECOMP_SOURCES", NON_TRANSLATOR_RECOMP_SOURCES),
    ] {
        for &rel in list {
            assert!(root.join(rel).is_file(), "{label} lists missing file {rel}");
            if rel.starts_with("src/gpu/recomp/") {
                assert!(accounted.insert(rel.to_string()), "duplicate recomp source entry: {rel}");
            }
        }
    }

    let missing: Vec<&String> = found.iter().filter(|rel| !accounted.contains(*rel)).collect();
    assert!(
        missing.is_empty(),
        "unaccounted non-test files under src/gpu/recomp/ (add to TRANSLATOR_SOURCES, PER_LANE_SOURCES, or NON_TRANSLATOR_RECOMP_SOURCES): {missing:?}"
    );

    for rel in &found {
        if rel.starts_with("src/gpu/recomp/emit/") {
            assert!(
                TRANSLATOR_SOURCES.contains(&rel.as_str()),
                "emit submodule {rel} must be in TRANSLATOR_SOURCES"
            );
        }
        if rel.starts_with("src/gpu/recomp/lower/") {
            assert!(
                PER_LANE_SOURCES.contains(&rel.as_str()),
                "lower submodule {rel} must be in PER_LANE_SOURCES"
            );
        }
    }
}

#[test]
fn quoted_switches_are_whole_names_between_quotes() {
    let source = r#"var("UCL_B_2"); // UCL_COMMENT and "UCL_A"
        log("UCL_LOG=1 is on"); starts_with("UCL_"); var("UCL_B_2"); "UCL_lower""#;
    assert_eq!(quoted_switches(source), ["UCL_A", "UCL_B_2"]);
}

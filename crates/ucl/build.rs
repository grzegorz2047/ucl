use std::path::Path;
use std::process::Command;

// `pso.rs` also contains cache storage and pipeline setup. Keep it out of the source hash so
// those changes do not discard translations; bump this only when its container parsing,
// translation options, profiles, or post-translation HLSL changes.
const TRANSLATION_GLUE_REVISION: &str = "pso-glue-v5";

const LEGACY_TRANSLATOR_SOURCE_ID: &str = "35a3ab2f5e487481";

// FNV-1a over the sources' code without comments, layout or inline test modules, and the lists
// of those sources (`source_hash.rs`, tested with the crate)
#[path = "src/source_hash.rs"]
mod source_hash;
use source_hash::{
    add, add_code, add_source, direct_sources, PER_LANE_SOURCES, PREPARATION_LAYOUT_SOURCES, TRANSLATOR_SOURCES,
};

// Bump when the native builder (including the D3D12.X glue in real.rs) changes the
// mapping from a journal recipe to driver descriptors or blob acceptance. Shader
// translator/toolchain, driver, adapter, settings and per-file stamps are keyed separately.
const NATIVE_PREPARATION_ABI: &[u8] = b"ucl-native-preparation-v3";
const LEGACY_PIPELINE_LAYOUT_ID: &str = "8aeabcb8e2578671";

fn preparation_layout_id(root: &Path) -> u64 {
    let mut id = 0xcbf2_9ce4_8422_2325u64;
    add(&mut id, NATIVE_PREPARATION_ABI);
    for &relative in PREPARATION_LAYOUT_SOURCES {
        println!("cargo:rerun-if-changed={relative}");
        add(&mut id, relative.as_bytes());
        add(&mut id, &[0]);
        add_code(&mut id, &std::fs::read(root.join(relative)).expect("read pipeline layout input"));
        add(&mut id, &[0]);
    }
    id
}

fn preparation_source_id(mut id: u64) -> u64 {
    for name in ["TARGET", "PROFILE", "CARGO_ENCODED_RUSTFLAGS", "OPT_LEVEL", "DEBUG"] {
        add(&mut id, name.as_bytes());
        add(&mut id, std::env::var(name).unwrap_or_default().as_bytes());
        add(&mut id, &[0]);
    }
    let rustc = std::process::Command::new(std::env::var_os("RUSTC").expect("rustc"))
        .arg("-vV").output().expect("read compiler identity");
    assert!(rustc.status.success());
    add_source(&mut id, &rustc.stdout);
    let mut features: Vec<_> = std::env::vars()
        .filter(|(name, _)| {
            name.starts_with("CARGO_FEATURE_")
                && name != "CARGO_FEATURE_DEFAULT"
                && !name.starts_with("CARGO_FEATURE_T_")
        })
        .collect();
    features.sort();
    for (name, value) in features { add(&mut id, name.as_bytes()); add(&mut id, value.as_bytes()); add(&mut id, &[0]); }
    id
}

fn main() {
    println!("cargo:rerun-if-env-changed=RUSTC");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let rustc_version = Command::new(rustc).arg("--version").output().ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .filter(|version| !version.is_empty())
        .unwrap_or_else(|| "unknown".to_owned());
    println!("cargo:rustc-env=UCL_BUILD_RUSTC={rustc_version}");
    println!("cargo:rustc-env=UCL_BUILD_PROFILE={}", std::env::var("PROFILE").unwrap_or_else(|_| "unknown".into()));
    println!("cargo:rustc-env=UCL_BUILD_OPT_LEVEL={}", std::env::var("OPT_LEVEL").unwrap_or_else(|_| "unknown".into()));
    println!("cargo:rustc-env=UCL_BUILD_DEBUG_ASSERTIONS={}", std::env::var("DEBUG").unwrap_or_else(|_| "unknown".into()));

    // ucl.exe without high-entropy ASLR: the title's memory then lies under 2^40, which a
    // retail title's BVH builder requires of its GPU addresses (#585, PR #631)
    match std::env::var("CARGO_CFG_TARGET_ENV").as_deref() {
        Ok("msvc") => println!("cargo:rustc-link-arg-bin=ucl=/HIGHENTROPYVA:NO"),
        Ok("gnu") => println!("cargo:rustc-link-arg-bin=ucl=-Wl,--disable-high-entropy-va"),
        _ => {}
    }
    let root = std::path::PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"),
    );
    let layout = preparation_layout_id(&root);
    println!("cargo:rustc-env=UCL_PIPELINE_LAYOUT_ID={layout:016x}");
    println!("cargo:rustc-env=UCL_LEGACY_PIPELINE_LAYOUT_ID={LEGACY_PIPELINE_LAYOUT_ID}");
    println!("cargo:rustc-env=UCL_NATIVE_PREPARATION_ID={:016x}", preparation_source_id(layout));
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    add(&mut h, b"ucl-translator-source-v2\0");
    add(&mut h, TRANSLATION_GLUE_REVISION.as_bytes());
    add(&mut h, &[0]);
    for relative in TRANSLATOR_SOURCES {
        println!("cargo:rerun-if-changed={relative}");
        add(&mut h, relative.as_bytes());
        add(&mut h, &[0]);
        add_code(&mut h, &std::fs::read(root.join(relative)).expect("read shader translator source"));
        add(&mut h, &[0]);
    }
    println!("cargo:rustc-env=UCL_TRANSLATOR_SOURCE_ID={h:016x}");
    println!("cargo:rustc-env=UCL_LEGACY_TRANSLATOR_SOURCE_ID={LEGACY_TRANSLATOR_SOURCE_ID}");
    let mut p = 0xcbf2_9ce4_8422_2325u64;
    for relative in PER_LANE_SOURCES {
        println!("cargo:rerun-if-changed={relative}");
        add(&mut p, relative.as_bytes());
        add(&mut p, &[0]);
        add_code(&mut p, &std::fs::read(root.join(relative)).expect("read per-lane source"));
        add(&mut p, &[0]);
    }
    println!("cargo:rustc-env=UCL_PER_LANE_SOURCE_ID={p:016x}");
    // a directory: cargo looks at every file under it
    println!("cargo:rerun-if-changed=src/gpu/dxil");
    let mut sources = Vec::new();
    direct_sources(&root.join("src/gpu/dxil"), &mut sources);
    sources.sort();
    let mut d = 0xcbf2_9ce4_8422_2325u64;
    for path in &sources {
        add(&mut d, path.strip_prefix(&root).unwrap_or(path).to_string_lossy().replace('\\', "/").as_bytes());
        add(&mut d, &[0]);
        add_code(&mut d, &std::fs::read(path).expect("read direct DXIL source"));
        add(&mut d, &[0]);
    }
    println!("cargo:rustc-env=UCL_DIRECT_DXIL_SOURCE_ID={d:016x}");
    write_known_switches(&root);
}

/// `OUT_DIR/known_switches.rs`: every `"UCL_*"` in the sources, sorted, for `host::unknown_switches`.
/// Not from the test files, nor from `warm_settings.rs`, which lists names of others and reads none.
fn write_known_switches(root: &Path) {
    // (any source may gain a switch; what else is printed here does not change by that)
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=build.rs");
    let mut files = Vec::new();
    direct_sources(&root.join("src"), &mut files);
    let mut names = std::collections::BTreeSet::new();
    for path in files.iter().filter(|p| !p.ends_with("warm_settings.rs")) {
        names.extend(source_hash::quoted_switches(&std::fs::read_to_string(path).expect("read source")));
    }
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    std::fs::write(out.join("known_switches.rs"), format!("&{names:#?}\n").replace('{', "[").replace('}', "]"))
        .expect("write known_switches.rs");
}

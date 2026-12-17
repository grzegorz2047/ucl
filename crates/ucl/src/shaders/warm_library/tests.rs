#![cfg(feature = "t-core-host")]
use super::*;
use crate::gpu::recomp;
use std::mem::ManuallyDrop;
use windows::Win32::Graphics::Direct3D12::*;

#[test]
fn semantic_inputs_each_invalidate_the_receipt() {
    let base = compatibility(4, 7);
    let mut changed = base.clone(); changed.layout ^= 1; assert_ne!(base, changed);
    let mut changed = base.clone(); changed.translation ^= 1; assert_ne!(base, changed);
    let mut changed = base.clone(); changed.settings ^= 1; assert_ne!(base, changed);
    let mut changed = base.clone(); changed.windows ^= 1; assert_ne!(base, changed);
    let mut changed = base.clone(); changed.driver ^= 1; assert_ne!(base, changed);
}

#[test]
fn status_names_each_changed_identity() {
    let base = compatibility(4, 7);
    let mut changed = base.clone();
    changed.layout ^= 1;
    changed.translation ^= 1;
    changed.settings ^= 1;
    changed.windows ^= 1;
    changed.driver ^= 1;
    let names = semantic_changes(&base, &changed).join(", ");
    for name in ["layout", "translation", "settings", "windows", "driver"] { assert!(names.contains(name)); }
}

#[test]
fn known_identity_changes_migrate_only_outside_strict_mode() {
    let expected = compatibility(4, 7);
    let mut saved = expected.clone();
    saved.layout = u64::from_str_radix(env!("UCL_LEGACY_PIPELINE_LAYOUT_ID"), 16).unwrap();
    saved.translation = crate::gpu::recomp::pso::legacy_translation_cache_identity();
    saved.settings = super::super::legacy_warm_settings_key();
    assert!(compatible_identity_migration(&saved, &expected));
    assert_eq!(identity_migration("graphics", &saved, &expected, false), Ok(true));
    assert!(identity_migration("graphics", &saved, &expected, true).is_err());
}

#[test]
fn unrelated_identity_changes_never_migrate() {
    let expected = compatibility(4, 7);
    let mut saved = expected.clone();
    saved.driver ^= 1;
    assert!(!compatible_identity_migration(&saved, &expected));
    assert!(identity_migration("graphics", &saved, &expected, false).is_err());
}

#[test]
fn a_v1_receipt_becomes_independent_v2_components() {
    let dir = std::env::temp_dir().join(format!("ucl-library-v1-receipt-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let old = LegacyReceipt {
        semantic: LegacySemantic { version: 1, corpus: [3; 32], layout: 4, translation: 5, settings: 6, windows: 7, driver: 8 },
        graphics_bytes: Some(9),
        compute_bytes: Some(10),
    };
    std::fs::write(dir.join(LEGACY_RECEIPT), super::super::warm_replay::receipt_bytes(&old).unwrap()).unwrap();
    let (new, legacy) = read(&dir).unwrap();
    assert!(legacy);
    assert_eq!(new.version, VERSION);
    assert_eq!(new.corpus, [3; 32]);
    assert_eq!(new.graphics.unwrap().bytes, 9);
    assert_eq!(new.compute.unwrap().bytes, 10);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn corrupt_and_truncated_receipts_do_not_parse() {
    let dir = std::env::temp_dir().join(format!("ucl-library-receipt-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(RECEIPT);
    std::fs::write(&path, b"{").unwrap();
    assert!(super::super::warm_replay::read_receipt::<Receipt>(&path).is_none());
    std::fs::write(&path, b"not json").unwrap();
    assert!(super::super::warm_replay::read_receipt::<Receipt>(&path).is_none());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn corrupt_v2_receipt_does_not_fall_back_to_v1() {
    let dir = std::env::temp_dir().join(format!("ucl-library-no-v1-fallback-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let old = LegacyReceipt {
        semantic: LegacySemantic { version: 1, corpus: [3; 32], layout: 4, translation: 5, settings: 6, windows: 7, driver: 8 },
        graphics_bytes: Some(9),
        compute_bytes: Some(10),
    };
    std::fs::write(dir.join(LEGACY_RECEIPT), super::super::warm_replay::receipt_bytes(&old).unwrap()).unwrap();
    std::fs::write(dir.join(RECEIPT), b"{").unwrap();
    assert!(read(&dir).is_none());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn adapter_identity_matches_the_device_identity() {
    let pipelines = match Pipelines::new() {
        Ok(pipelines) => pipelines,
        Err(reason) => { recomp::runner::skip_test(&reason); return; }
    };
    let from_device = crate::hle::d3d12x::real::preparation_driver_identity(&pipelines.dev);
    let from_adapter = crate::hle::d3d12x::real::preparation_driver_identity_for_adapter("auto");
    assert!(from_device.is_some());
    assert_eq!(from_device, from_adapter);
}

#[test]
fn incomplete_preparation_never_publishes_a_receipt() {
    let pipelines = match Pipelines::new() {
        Ok(pipelines) => pipelines,
        Err(reason) => { recomp::runner::skip_test(&reason); return; }
    };
    if !NativeLibrary::supported(&pipelines.dev) {
        recomp::runner::skip_test("adapter does not support pipeline libraries");
        return;
    }
    let root = std::env::temp_dir().join(format!("ucl-incomplete-library-{}", std::process::id()));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
    let _cleanup = Cleanup(root.clone());
    let dir = root.join(".ucl/pso-corpus");
    std::fs::create_dir_all(dir.join("compute")).unwrap();
    std::fs::write(dir.join("complete"), "0 1\n").unwrap();
    std::fs::write(dir.join("windows"), "1\n").unwrap();
    std::fs::write(dir.join("identity"), "01".repeat(32)).unwrap();
    std::fs::write(dir.join("compute/0000000000000001.dxbc"), b"fixture").unwrap();
    let corpus = super::super::pso_corpus::discover(&root).unwrap().unwrap();
    assert!(publish(&corpus, &pipelines.dev).is_err());
    assert!(!dir.join(RECEIPT).exists());
}

#[test]
fn cold_publish_makes_an_unchanged_corpus_reusable() {
    if let Err(reason) = recomp::dxc::location() {
        recomp::runner::skip_test(&format!("no DXC: {reason}"));
        return;
    }
    let pipelines = match Pipelines::new() {
        Ok(pipelines) => pipelines,
        Err(reason) => { recomp::runner::skip_test(&reason); return; }
    };
    if !NativeLibrary::supported(&pipelines.dev) {
        recomp::runner::skip_test("adapter does not support pipeline libraries");
        return;
    }
    let root = std::env::temp_dir().join(format!("ucl-warm-library-{}", std::process::id()));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
    let _cleanup = Cleanup(root.clone());
    let dir = root.join(".ucl/pso-corpus");
    std::fs::create_dir_all(dir.join("compute")).unwrap();
    std::fs::write(dir.join("complete"), "0 1\n").unwrap();
    std::fs::write(dir.join("windows"), "1\n").unwrap();
    std::fs::write(dir.join("identity"), "01".repeat(32)).unwrap();
    std::fs::write(dir.join("compute/0000000000000001.dxbc"), b"fixture").unwrap();
    let corpus = super::super::pso_corpus::discover(&root).unwrap().unwrap();

    let source = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer b:register(u0);\n[RootSignature(RS)][numthreads(1,1,1)] void main(){b.Store(0,1);}";
    let dxil = recomp::dxc::compile(source, "main", "cs_6_6", &[]).unwrap();
    let signature: ID3D12RootSignature = unsafe { pipelines.dev.CreateRootSignature(0, &dxil) }.unwrap();
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(signature)),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
        ..Default::default()
    };
    let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }.unwrap();
    let _serial = super::super::pipeline_library::BUILD_TEST.lock().unwrap_or_else(|e| e.into_inner());
    super::super::pipeline_library::abort();
    assert!(super::super::pipeline_library::begin(&pipelines.dev, None).unwrap());
    super::super::pipeline_library::store("fixture.pso".into(), &pso).unwrap();
    super::super::pipeline_library::finish(&dir.join("compute.plib.pending")).unwrap();
    publish(&corpus, &pipelines.dev).unwrap();
    assert!(dir.join(RECEIPT).is_file() && dir.join(COMPUTE).is_file());
    assert!(!dir.join("compute.plib.pending").exists());
    assert!(take_ready().unwrap().compute.is_some());
    let current = super::super::warm_replay::read_receipt::<Receipt>(&dir.join(RECEIPT)).unwrap();
    let compute = current.compute.as_ref().unwrap();
    let old = LegacyReceipt {
        semantic: LegacySemantic {
            version: 1,
            corpus: current.corpus,
            layout: compute.compatibility.layout,
            translation: compute.compatibility.translation,
            settings: compute.compatibility.settings,
            windows: compute.compatibility.windows,
            driver: compute.compatibility.driver,
        },
        graphics_bytes: None,
        compute_bytes: Some(compute.bytes),
    };
    std::fs::write(dir.join(LEGACY_RECEIPT), super::super::warm_replay::receipt_bytes(&old).unwrap()).unwrap();
    std::fs::remove_file(dir.join(RECEIPT)).unwrap();
    std::fs::remove_file(dir.join("compute/0000000000000001.dxbc")).unwrap();
    std::fs::write(root.join("shaders.rpf"), b"invalid pack that the fast path must not read").unwrap();
    let progress = super::super::LaunchPreparation { adapter: "auto".into(), ..Default::default() };
    super::super::prepare_for_launch(&root, &progress).unwrap();
    assert_eq!(progress.done.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert_eq!(progress.total.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert!(!dir.join(RECEIPT).exists(), "migration waits for the runtime device to validate both libraries");
    super::super::pipeline_library::activate(&pipelines.dev).unwrap();
    assert!(dir.join(RECEIPT).exists(), "runtime validation commits the migrated receipt");
    assert!(super::super::pipeline_library::load_compute("fixture.pso", &desc).is_some());
    assert!(super::super::pipeline_library::load_compute("missing.pso", &desc).is_none());
    let final_path = dir.join(COMPUTE);
    let valid = std::fs::read(&final_path).unwrap();
    std::fs::write(&final_path, b"corrupt").unwrap();
    assert!(!reuse(&corpus, "auto", false));
    std::fs::remove_file(&final_path).unwrap();
    assert!(!reuse(&corpus, "auto", false));
    std::fs::write(&final_path, valid).unwrap();
    std::fs::write(dir.join("identity"), "02".repeat(32)).unwrap();
    let changed = super::super::pso_corpus::summary(&root).unwrap().unwrap();
    assert!(!reuse(&changed, "auto", false));
    drop(ManuallyDrop::into_inner(desc.pRootSignature));
}

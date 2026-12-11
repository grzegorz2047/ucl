use super::*;
use crate::hle::d3d12x::real::driver_cache;
use crate::shaders::{compute_library_name, PipelineRoot};
use std::mem::ManuallyDrop;
use std::sync::atomic::AtomicU64;
use windows::Win32::Graphics::Direct3D12::*;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ucl-local-plib-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn env_parsing_and_budget_helpers_behave_safely() {
    assert!(!parse_enabled(None));
    assert!(!parse_enabled(Some("")));
    assert!(!parse_enabled(Some("0")));
    assert!(!parse_enabled(Some("false")));
    assert!(!parse_enabled(Some("off")));
    assert!(parse_enabled(Some("1")));
    assert!(parse_enabled(Some(" 1 ")));
    assert!(parse_enabled(Some("true")));
    assert!(parse_enabled(Some("ON")));

    assert_eq!(parse_max_bytes(None), DEFAULT_MAX_MB << 20);
    assert_eq!(parse_max_bytes(Some("")), DEFAULT_MAX_MB << 20);
    assert_eq!(parse_max_bytes(Some("invalid")), DEFAULT_MAX_MB << 20);
    assert_eq!(parse_max_bytes(Some("0")), 0);
    assert_eq!(parse_max_bytes(Some("256")), 256 << 20);
    assert_eq!(parse_max_bytes(Some(" 64 ")), 64 << 20);
    assert_eq!(parse_max_bytes(Some("999999")), 4096 << 20);

    assert_eq!(compute_budget_bytes(512 << 20, false), 512 << 20);
    let split_compute = compute_budget_bytes(512 << 20, true);
    assert!(split_compute > 0 && split_compute < (512 << 20));
    assert_eq!(compute_budget_bytes(16 << 20, true), 16 << 20);
    assert_eq!(soft_budget_limit(0), 0);
    assert_eq!(soft_budget_limit(512 << 20), (512 << 20) - (8 << 20));
    assert_eq!(soft_budget_limit(64 << 20), (64 << 20) - (4 << 20));
}

#[test]
fn receipt_round_trips_and_invalidates_on_every_mismatch_and_cap() {
    let temp = TempDir::new("receipt");
    let dir = temp.path();
    let compute_bytes = vec![0xAAu8; 4096];
    let graphics_bytes = vec![0x55u8; 8192];
    std::fs::write(dir.join(COMPUTE_FILE), &compute_bytes).unwrap();
    std::fs::write(dir.join(GRAPHICS_FILE), &graphics_bytes).unwrap();

    let base_compat = LocalCompatibility {
        layout: 0x1111_2222_3333_4444,
        translation: 0x5555_6666_7777_8889,
        settings: 0x9999_AAAA_BBBB_CCCC,
        windows: 4,
        driver: 0xDEAD_BEEF_CAFE_BABE,
    };
    let receipt = LocalReceipt {
        version: RECEIPT_VERSION,
        compatibility: base_compat.clone(),
        compute: Some(LocalComponent {
            bytes: compute_bytes.len() as u64,
            count: 17,
        }),
        graphics: Some(LocalComponent {
            bytes: graphics_bytes.len() as u64,
            count: 42,
        }),
        source_fingerprint: Some(0x1234_5678),
    };
    write_receipt_atomic(dir, &receipt).unwrap();

    let total = (compute_bytes.len() + graphics_bytes.len()) as u64;
    let loaded = validate_and_load_bytes(dir, &base_compat, total)
        .expect("matching receipt and files must validate");
    assert_eq!(loaded.compute_count, 17);
    assert_eq!(loaded.graphics_count, 42);
    assert_eq!(loaded.compute_bytes, compute_bytes.len() as u64);
    assert_eq!(loaded.graphics_bytes, graphics_bytes.len() as u64);
    assert_eq!(loaded.compute.as_deref(), Some(compute_bytes.as_slice()));
    assert_eq!(loaded.graphics.as_deref(), Some(graphics_bytes.as_slice()));

    // Each compatibility field must independently invalidate the receipt.
    let mut changed = base_compat.clone();
    changed.driver ^= 1;
    let err = validate_and_load_bytes(dir, &changed, total).unwrap_err();
    assert!(err.reason().contains("driver"), "unexpected reason: {}", err.reason());

    let mut changed = base_compat.clone();
    changed.layout ^= 1;
    let err = validate_and_load_bytes(dir, &changed, total).unwrap_err();
    assert!(err.reason().contains("layout"), "unexpected reason: {}", err.reason());

    let mut changed = base_compat.clone();
    changed.translation ^= 1;
    let err = validate_and_load_bytes(dir, &changed, total).unwrap_err();
    assert!(err.reason().contains("translation"), "unexpected reason: {}", err.reason());

    let mut changed = base_compat.clone();
    changed.translation = 0;
    let err = validate_and_load_bytes(dir, &changed, total).unwrap_err();
    assert!(err.reason().contains("translation"), "unexpected reason: {}", err.reason());

    let mut changed = base_compat.clone();
    changed.settings ^= 1;
    let err = validate_and_load_bytes(dir, &changed, total).unwrap_err();
    assert!(err.reason().contains("settings"), "unexpected reason: {}", err.reason());

    let mut changed = base_compat.clone();
    changed.windows ^= 1;
    let err = validate_and_load_bytes(dir, &changed, total).unwrap_err();
    assert!(err.reason().contains("windows"), "unexpected reason: {}", err.reason());

    // Memory cap enforcement (UCL_LOCAL_PIPELINE_LIBRARY_MB).
    let err = validate_and_load_bytes(dir, &base_compat, total - 1).unwrap_err();
    assert!(
        err.reason().contains("UCL_LOCAL_PIPELINE_LIBRARY_MB"),
        "unexpected cap reason: {}",
        err.reason(),
    );
    let err = validate_and_load_bytes(dir, &base_compat, 0).unwrap_err();
    assert!(
        err.reason().contains("UCL_LOCAL_PIPELINE_LIBRARY_MB"),
        "unexpected zero-cap reason: {}",
        err.reason(),
    );

    // Byte-size mismatch on disk invalidates cleanly.
    std::fs::write(dir.join(COMPUTE_FILE), b"short").unwrap();
    let err = validate_and_load_bytes(dir, &base_compat, total).unwrap_err();
    assert!(
        err.reason().contains("size mismatch"),
        "unexpected size mismatch reason: {}",
        err.reason(),
    );
    std::fs::write(dir.join(COMPUTE_FILE), &compute_bytes).unwrap();

    // Missing .plib file invalidates cleanly.
    std::fs::remove_file(dir.join(GRAPHICS_FILE)).unwrap();
    let err = validate_and_load_bytes(dir, &base_compat, total).unwrap_err();
    assert!(
        err.reason().contains("missing"),
        "unexpected missing file reason: {}",
        err.reason(),
    );
    std::fs::write(dir.join(GRAPHICS_FILE), &graphics_bytes).unwrap();

    // Unsupported receipt version invalidates cleanly.
    let mut bad_ver = receipt.clone();
    bad_ver.version = RECEIPT_VERSION + 1;
    write_receipt_atomic(dir, &bad_ver).unwrap();
    let err = validate_and_load_bytes(dir, &base_compat, total).unwrap_err();
    assert!(
        err.reason().contains("version"),
        "unexpected version reason: {}",
        err.reason(),
    );

    // Empty component set invalidates cleanly.
    let mut empty = receipt.clone();
    empty.compute = None;
    empty.graphics = None;
    write_receipt_atomic(dir, &empty).unwrap();
    assert!(validate_and_load_bytes(dir, &base_compat, total).is_err());

    // Corrupt receipt invalidates cleanly.
    std::fs::write(dir.join(RECEIPT_FILE), b"corrupt-receipt-bytes").unwrap();
    let err = validate_and_load_bytes(dir, &base_compat, total).unwrap_err();
    assert!(err.reason().contains("corrupt"), "unexpected corrupt reason: {}", err.reason());

    // Missing receipt returns Absent.
    std::fs::remove_file(dir.join(RECEIPT_FILE)).unwrap();
    assert!(matches!(
        validate_and_load_bytes(dir, &base_compat, total),
        Err(LoadFailure::Absent(_)),
    ));
}

#[test]
fn consolidation_lookup_names_match_runtime_compute_graphics_and_stream_keys() {
    let dxil = b"DXBC-synthetic-compute-payload-for-key-parity-test";
    let samplers: [recomp::pso::StaticSampler; 2] = [
        ([0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888], false),
        ([0xAAAA_BBBB, 0xCCCC_DDDD, 0xEEEE_FFFF, 0x0102_0304], true),
    ];

    // Runtime `compute_pso::compute_container_scoped` (Whole / CachedWhole) and
    // `two_pass::finish_two_pass` query `driver_cache::name_for_root_node(dxil, flags, false, samplers, canonical_node_mask(node))`.
    for sampler_slice in [&[][..], &samplers[..1], &samplers[..]] {
        for flags in [0i32, 1i32] {
            let whole_0 = compute_library_name(dxil, flags, 0, PipelineRoot::Whole, sampler_slice);
            let whole_1 = compute_library_name(dxil, flags, 1, PipelineRoot::Whole, sampler_slice);
            let runtime_whole_0 = driver_cache::name_for_root_node(dxil, flags, false, sampler_slice, 0);
            let runtime_whole_1 = driver_cache::name_for_root_node(dxil, flags, false, sampler_slice, 1);
            assert_eq!(whole_0, runtime_whole_0);
            assert_eq!(whole_0, runtime_whole_1, "single-GPU NodeMask=1 must canonicalize to NodeMask=0");
            assert_eq!(whole_1, runtime_whole_1);

            let whole_node2 = compute_library_name(dxil, flags, 2, PipelineRoot::Whole, sampler_slice);
            assert_eq!(
                whole_node2,
                driver_cache::name_for_root_node(dxil, flags, false, sampler_slice, 2),
            );
            assert_ne!(whole_node2, whole_0);

            // Runtime `compute_pso::compute_container_scoped` (DirectChain / CachedDirectChain).
            let direct = compute_library_name(dxil, flags, 0, PipelineRoot::DirectChain, sampler_slice);
            assert_eq!(
                direct,
                driver_cache::name_for_chain_root_node(
                    dxil,
                    flags,
                    driver_cache::ChainRoot::DirectConstants,
                    sampler_slice,
                    0,
                ),
            );
            assert_ne!(direct, whole_0);

            // Indirect split chain root namespace.
            let indirect = compute_library_name(dxil, flags, 0, PipelineRoot::IndirectChain, sampler_slice);
            assert_eq!(
                indirect,
                driver_cache::name_for_chain_root_node(
                    dxil,
                    flags,
                    driver_cache::ChainRoot::IndirectCbv,
                    sampler_slice,
                    0,
                ),
            );
            assert_ne!(indirect, direct);
            assert_ne!(indirect, whole_0);
        }
    }

    // Legacy graphics (`graphics_pso.rs`), graphics streams (`graphics_stream.rs`), and two-pass
    // mesh streams (`two_pass.rs`) all call `driver_cache::graphics_name(hash, bytes)` directly
    // for both `pipeline_library::store` during consolidation and `load_graphics`/`load_stream` at
    // runtime.
    let gfx_name = driver_cache::graphics_name(0x0123_4567_89ab_cdef, 0x1234);
    assert_eq!(
        gfx_name,
        format!("gfx-g{:x}-0123456789abcdef-1234.pso", driver_cache::GENERATION),
    );
}

#[test]
fn pipeline_library_telemetry_snapshot_formats_hits_misses_and_loose_loads() {
    let snap = pipeline_library::TelemetrySnapshot {
        compute_hits: 120,
        compute_misses: 3,
        graphics_hits: 300,
        graphics_misses: 5,
        stream_hits: 80,
        stream_misses: 2,
    };
    assert_eq!(snap.hits(), 500);
    assert_eq!(snap.misses(), 10);
    assert_eq!(snap.total(), 510);
    let line = snap.format_line(7);
    assert_eq!(
        line,
        "pipeline-library: hits=500 (compute=120, graphics=300, stream=80), misses=10 (compute=3, graphics=5, stream=2), loose_blob_loads=7",
    );
}

#[test]
fn live_d3d12_local_library_round_trips_and_loads_compute_pso() {
    let _serial = pipeline_library::BUILD_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Err(reason) = recomp::dxc::location() {
        recomp::runner::skip_test(&format!("no DXC: {reason}"));
        return;
    }
    let pipelines = match Pipelines::new() {
        Ok(p) => p,
        Err(reason) => {
            recomp::runner::skip_test(&format!("no D3D12 device: {reason}"));
            return;
        }
    };
    if !NativeLibrary::supported(&pipelines.dev) {
        recomp::runner::skip_test("adapter does not support D3D12 pipeline libraries");
        return;
    }
    let Some(driver) = pipelines.scope.digest() else {
        recomp::runner::skip_test("driver cache scope unavailable");
        return;
    };
    if recomp::pso::translation_cache_identity() == 0 {
        recomp::runner::skip_test("translation cache disabled");
        return;
    }

    let source = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer output : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() { output.Store(0, 77); }
"#;
    let dxil = recomp::dxc::compile(source, "main", "cs_6_6", &[]).expect("DXC compile");
    let root: ID3D12RootSignature = unsafe { pipelines.dev.CreateRootSignature(0, &dxil) }
        .expect("create root signature");
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root)),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: dxil.as_ptr().cast(),
            BytecodeLength: dxil.len(),
        },
        ..Default::default()
    };
    let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
        .expect("create compute PSO");

    let key = compute_library_name(&dxil, 0, 0, PipelineRoot::Whole, &[]);
    let temp = TempDir::new("live-gpu");
    let dir = temp.path();
    let compute_path = dir.join(COMPUTE_FILE);
    let windows = configured_windows();

    pipeline_library::abort();
    assert!(pipeline_library::begin(&pipelines.dev, None).expect("begin local compute library"));
    pipeline_library::store(key.clone(), &pso).expect("store compute PSO");
    let stats = pipeline_library::finish_bounded(&compute_path, 64 << 20)
        .expect("finish bounded")
        .expect("non-empty stats");
    assert_eq!(stats.count, 1);
    assert_eq!(stats.imported, 0);
    assert!(stats.bytes > 0);

    // Incremental pass with previous library imports the exact stored entry.
    assert!(
        pipeline_library::begin(&pipelines.dev, Some(&compute_path))
            .expect("begin incremental local compute library")
    );
    let imported = pipeline_library::load_compute(&key, &desc).expect("import from previous .plib");
    pipeline_library::store(key.clone(), &imported).expect("re-store imported compute PSO");
    drop(imported);
    let stats2 = pipeline_library::finish_bounded(&compute_path, 64 << 20)
        .expect("finish incremental bounded")
        .expect("non-empty incremental stats");
    assert_eq!(stats2.count, 1);
    assert_eq!(stats2.imported, 1);

    let receipt = LocalReceipt {
        version: RECEIPT_VERSION,
        compatibility: LocalCompatibility::current(driver, windows),
        compute: Some(LocalComponent {
            bytes: stats2.bytes,
            count: stats2.count,
        }),
        graphics: None,
        source_fingerprint: None,
    };
    write_receipt_atomic(dir, &receipt).expect("write receipt");

    let opened = open_validated(dir, &pipelines.dev, windows, 64 << 20)
        .expect("open validated local library");
    assert_eq!(opened.compute_count, 1);
    assert_eq!(opened.graphics_count, 0);
    assert!(opened.graphics.is_none());
    let compute_lib = opened.compute.expect("compute NativeLibrary");
    let loaded = compute_lib
        .load_compute(&key, &desc)
        .expect("load_compute from reopened local library");
    assert!(unsafe { loaded.GetCachedBlob() }.is_ok());
    assert!(compute_lib.load_compute("missing.pso", &desc).is_err());

    // Cap smaller than serialized bytes must be rejected cleanly before loading.
    assert!(matches!(
        open_validated(dir, &pipelines.dev, windows, stats2.bytes - 1),
        Err(LoadFailure::Fallback(_)),
    ));
    // Mismatched windows must be rejected cleanly.
    assert!(matches!(
        open_validated(dir, &pipelines.dev, windows ^ 1, 64 << 20),
        Err(LoadFailure::Absent(_)),
    ));

    drop(loaded);
    drop(compute_lib);
    drop(pso);
    drop(ManuallyDrop::into_inner(desc.pRootSignature));
}

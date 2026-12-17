#![cfg(feature = "t-core-host")]
use super::{
    default_pipeline_threads, default_pipeline_threads_for_workers, inferred_outer_workers,
    pipeline_cap_kb, prepare_chain_fallback_roots, PipelineRoot,
};

#[test]
fn the_cap_is_8_mib_unless_set_and_off_at_zero() {
    assert_eq!(pipeline_cap_kb(None), 8192);
    assert_eq!(pipeline_cap_kb(Some("512")), 512);
    assert_eq!(pipeline_cap_kb(Some("0")), 0);
    // not a number: the default, not a crash
    assert_eq!(pipeline_cap_kb(Some("off")), 8192);
}

#[test]
fn driver_threads_follow_the_core_and_memory_limits() {
    assert_eq!(default_pipeline_threads(24, Some(128)), 24);
    assert_eq!(default_pipeline_threads(24, Some(16)), 8);
    assert_eq!(default_pipeline_threads(8, None), 4);
    assert_eq!(default_pipeline_threads(64, Some(512)), 32);
    assert_eq!(default_pipeline_threads(4, Some(1)), 1);
}

#[test]
fn multi_worker_pipeline_threads_bound_cross_process_concurrency() {
    // Single process matches `default_pipeline_threads`.
    assert_eq!(default_pipeline_threads_for_workers(24, Some(16), 1), 8);
    assert_eq!(default_pipeline_threads_for_workers(24, Some(128), 1), 24);

    // Multi-worker splits `min(cores, RAM_GB / 2)` across `outer_workers` and caps each worker
    // to `1..=4` so 16 GiB hosts never multiply into 14–24 concurrent driver compiles.
    assert_eq!(default_pipeline_threads_for_workers(16, Some(16), 2), 4);
    assert_eq!(default_pipeline_threads_for_workers(16, Some(15), 2), 3);
    assert_eq!(default_pipeline_threads_for_workers(16, Some(16), 4), 2);
    assert_eq!(default_pipeline_threads_for_workers(16, Some(15), 4), 1);
    assert_eq!(default_pipeline_threads_for_workers(16, Some(16), 8), 1);
    assert_eq!(default_pipeline_threads_for_workers(8, Some(64), 4), 2);
    assert_eq!(default_pipeline_threads_for_workers(24, Some(128), 2), 4);
    assert_eq!(default_pipeline_threads_for_workers(24, Some(128), 8), 3);
    assert_eq!(default_pipeline_threads_for_workers(8, None, 2), 2);
    assert_eq!(default_pipeline_threads_for_workers(8, None, 4), 1);

    // Outer-worker inference prefers explicit `UCL_PREPARE_OUTER_WORKERS`, then
    // `UCL_PREPARE_WORKERS` when in a child/slice, then slice denominator, then 2 for children.
    assert_eq!(inferred_outer_workers(Some("4"), Some("0/16"), Some("8"), true), 4);
    assert_eq!(inferred_outer_workers(None, Some("0/16"), Some("4"), true), 4);
    assert_eq!(inferred_outer_workers(None, Some("1/4"), None, false), 4);
    assert_eq!(inferred_outer_workers(None, None, None, true), 2);
    assert_eq!(inferred_outer_workers(None, None, Some("8"), false), 1);
}

#[test]
fn stale_blob_cannot_bypass_the_offline_pipeline_cap() {
    use super::{Pipelines, recomp, Ordering};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};
    // Pipelines::make* stores into the process-wide library builder that the library tests begin.
    let _serial = crate::shaders::pipeline_library::BUILD_TEST.lock().unwrap_or_else(|e| e.into_inner());

    struct Scratch(std::path::PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }
    if let Err(reason) = recomp::dxc::location() {
        recomp::runner::skip_test(&format!("no DXC: {reason}"));
        return;
    }
    let mut pipelines = match Pipelines::new() {
        Ok(pipelines) => pipelines,
        Err(reason) => {
            recomp::runner::skip_test(&format!("no D3D12 device: {reason}"));
            return;
        }
    };
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let scratch = Scratch(std::env::temp_dir().join(format!("ucl-stale-pso-{}-{nonce}", std::process::id())));
    std::fs::create_dir(&scratch.0).expect("scratch cache directory");
    let hlsl = "RWByteAddressBuffer mem : register(u2); [numthreads(1,1,1)] void main() { mem.Store(0, 42); }";
    let dxil = recomp::dxc::compile(hlsl, "main", "cs_6_6", &[]).expect("DXC compile");
    let path = scratch.0.join("stale.pso");
    std::fs::write(&path, b"deliberately invalid cached PSO").expect("stale blob");

    pipelines.max_dxil = dxil.len() - 1;
    let start = Instant::now();
    pipelines.make_with_cache_path(&recomp::pso::Compiled { dispatch_chain: None, dxil: dxil.clone(), samplers: vec![], dispatch_remap: None }, Some(path.clone()));
    let elapsed = start.elapsed();
    let capped = pipelines.capped.load(Ordering::Relaxed);
    let made = pipelines.made.load(Ordering::Relaxed);
    let refused = pipelines.refused.load(Ordering::Relaxed);
    let output = recomp::runner::dispatch(&dxil, [1, 1, 1], &[], &[0; 64]).expect("runtime GPU dispatch");
    println!("adapter={} dxil_bytes={} offline_ms={} capped={} made={} refused={} gpu_word0={}", recomp::runner::adapter().unwrap_or_default(), dxil.len(), elapsed.as_millis(), capped, made, refused, output[0]);
    assert_eq!(output[0], 42);
    assert_eq!((capped, made, refused), (1, 0, 0));
    assert!(!path.exists(), "rejected blob should not be retried next run");
}

/// #2939: a driver that takes a blob it cannot use (here the stock pipeline's blob with 16
/// bytes appended, ettehn's 1,418 → 1,402 byte case) returns a pipeline compiled from the
/// DXIL. That pipeline is made with one native create, and its own blob replaces the stale one.
#[test]
fn a_stale_blob_the_driver_takes_is_made_with_one_create_and_replaced() {
    use super::{Pipelines, recomp, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    use windows::Win32::Graphics::Direct3D12::*;

    struct Scratch(std::path::PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }
    if let Err(reason) = recomp::dxc::location() {
        recomp::runner::skip_test(&format!("no DXC: {reason}"));
        return;
    }
    let pipelines = match Pipelines::new() {
        Ok(pipelines) => pipelines,
        Err(reason) => {
            recomp::runner::skip_test(&format!("no D3D12 device: {reason}"));
            return;
        }
    };
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let scratch = Scratch(std::env::temp_dir().join(format!("ucl-padded-pso-{}-{nonce}", std::process::id())));
    std::fs::create_dir(&scratch.0).expect("scratch cache directory");
    let hlsl = "RWByteAddressBuffer mem : register(u2); [numthreads(1,1,1)] void main() { mem.Store(0, 42); }";
    let dxil = recomp::dxc::compile(hlsl, "main", "cs_6_6", &[]).expect("DXC compile");
    let compiled = recomp::pso::Compiled { dispatch_chain: None, dxil, samplers: vec![], dispatch_remap: None };
    let path = scratch.0.join("padded.pso");

    pipelines.make_with_cache_path(&compiled, Some(path.clone()));
    let good = std::fs::read(&path).expect("the driver's blob of the first build");
    assert_eq!(pipelines.native_creates.load(Ordering::Relaxed), 1);

    let mut padded = good.clone();
    padded.extend([0; 16]);
    // whether this driver takes the padded blob at all: one that refuses it never gets here
    let rs = recomp::pso::abi_root_signature_with(&pipelines.dev, true, &[]).expect("ABI root signature");
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(rs)),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: compiled.dxil.as_ptr().cast(), BytecodeLength: compiled.dxil.len() },
        CachedPSO: D3D12_CACHED_PIPELINE_STATE { pCachedBlob: padded.as_ptr().cast(), CachedBlobSizeInBytes: padded.len() },
        ..Default::default()
    };
    let taken = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) };
    drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
    if let Err(e) = taken {
        recomp::runner::skip_test(&format!("the driver refuses a blob with bytes appended ({e}): no successful stale probe on this adapter"));
        return;
    }
    std::fs::write(&path, &padded).expect("padded blob");
    pipelines.make_with_cache_path(&compiled, Some(path.clone()));
    let creates = pipelines.native_creates.load(Ordering::Relaxed) - 1;
    let (made, refused, reused) = (pipelines.made.load(Ordering::Relaxed), pipelines.refused.load(Ordering::Relaxed), pipelines.reused.load(Ordering::Relaxed));
    let kept = std::fs::read(&path).expect("blob after the stale probe");
    println!("adapter={} good_blob={} padded_blob={} creates={creates} made={made} refused={refused} reused={reused} kept_blob={}", recomp::runner::adapter().unwrap_or_default(), good.len(), padded.len(), kept.len());
    assert_eq!((made, refused, reused), (2, 0, 0));
    assert_eq!(kept.len(), good.len(), "the stale blob is replaced by the driver's own");
    assert_eq!(creates, 1, "a successful stale probe is not created a second time");
}

#[test]
fn split_compute_program_prebuilds_and_caches_chain_pieces() {
    use super::{Pipelines, recomp, Ordering};
    use crate::hle::d3d12x::real::driver_cache;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};
    use windows::Win32::Graphics::Direct3D12::*;
    let _serial = crate::shaders::pipeline_library::BUILD_TEST.lock().unwrap_or_else(|e| e.into_inner());

    struct Scratch(std::path::PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }
    if let Err(reason) = recomp::dxc::location() {
        recomp::runner::skip_test(&format!("no DXC: {reason}"));
        return;
    }
    let mut pipelines = match Pipelines::new() {
        Ok(pipelines) => pipelines,
        Err(reason) => {
            recomp::runner::skip_test(&format!("no D3D12 device: {reason}"));
            return;
        }
    };
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let scratch = Scratch(std::env::temp_dir().join(format!("ucl-split-pso-{}-{nonce}", std::process::id())));
    std::fs::create_dir(&scratch.0).expect("scratch cache directory");
    pipelines.cache_dir = Some(scratch.0.clone());

    // Each piece binds the dispatch-chain UAV/CBV (space2), which only `dispatch_chain_root_signature`
    // declares: building them with the regular ABI root signature would be refused by D3D12.
    let piece0 = recomp::dxc::compile(
        "RWByteAddressBuffer mem : register(u2); RWByteAddressBuffer sc : register(u0, space2); \
             cbuffer ch : register(b0, space2) { uint4 meta; }; \
             [numthreads(1,1,1)] void main() { sc.Store(0, meta.w + 1); mem.Store(0, meta.x); }",
        "main",
        "cs_6_6",
        &[],
    )
    .expect("piece0 DXC compile");
    let piece1 = recomp::dxc::compile(
        "RWByteAddressBuffer mem : register(u2); RWByteAddressBuffer sc : register(u0, space2); \
             cbuffer ch : register(b0, space2) { uint4 meta; }; \
             [numthreads(1,1,1)] void main() { uint v = sc.Load(0); mem.Store(4, v + meta.w + 2); }",
        "main",
        "cs_6_6",
        &[],
    )
    .expect("piece1 DXC compile");
    // Larger than both pieces so a cap between piece size and whole size proves each piece
    // is capped individually rather than against the unsplit whole container.
    let whole = recomp::dxc::compile(
        "RWByteAddressBuffer mem : register(u2); \
             [numthreads(1,1,1)] void main() { \
             uint x = mem.Load(0); uint y = mem.Load(4); uint z = mem.Load(8); uint w = mem.Load(12); \
             mem.Store(0, x ^ y ^ z ^ w ^ 0x12345678u); mem.Store(4, (x + y) * (z + w) + 7u); \
             mem.Store(8, (x * 3u) ^ (y * 5u) ^ (z * 7u)); mem.Store(12, x + y + z + w); }",
        "main",
        "cs_6_6",
        &[],
    )
    .expect("whole DXC compile");
    let max_piece = piece0.len().max(piece1.len());
    let compiled = recomp::pso::Compiled {
        dispatch_chain: Some(Arc::new(crate::gpu::dxil::kernel::DispatchChain {
            pieces: vec![piece0.clone(), piece1.clone()],
            dwords_per_group: 4,
        })),
        dxil: whole.clone(),
        samplers: vec![],
        dispatch_remap: None,
    };

    pipelines.max_dxil = max_piece;
    pipelines.make(&compiled);
    let scope = pipelines.scope;
    let p0_path = scratch.0.join(driver_cache::scoped_name_for_root(&piece0, 0, true, &[], scope).unwrap());
    let p1_path = scratch.0.join(driver_cache::scoped_name_for_root(&piece1, 0, true, &[], scope).unwrap());
    let whole_path = scratch.0.join(driver_cache::scoped_name_for_root(&whole, 0, false, &[], scope).unwrap());
    assert_eq!(pipelines.split_programs.load(Ordering::Relaxed), 1);
    assert_eq!(pipelines.split_pieces.load(Ordering::Relaxed), 2);
    assert_eq!(pipelines.made.load(Ordering::Relaxed), 2);
    assert_eq!(pipelines.refused.load(Ordering::Relaxed), 0);
    assert_eq!(pipelines.reused.load(Ordering::Relaxed), 0);
    assert_eq!(pipelines.capped.load(Ordering::Relaxed), 0);
    assert!(p0_path.is_file() && p0_path.metadata().unwrap().len() > 0, "piece 0 .chain.pso missing");
    assert!(p1_path.is_file() && p1_path.metadata().unwrap().len() > 0, "piece 1 .chain.pso missing");
    assert!(!whole_path.exists(), "unsplit whole .pso should not be written for a split compute program");

    // Second pass reuses both cached piece blobs.
    pipelines.make(&compiled);
    assert_eq!(pipelines.reused.load(Ordering::Relaxed), 2);
    assert_eq!(pipelines.made.load(Ordering::Relaxed), 4);
    assert_eq!(pipelines.refused.load(Ordering::Relaxed), 0);

    // Runtime-side check: the dispatch-chain root signature accepts each cached .chain.pso blob.
    let chain_rs = recomp::pso::dispatch_chain_root_signature(&pipelines.dev, &[]).expect("dispatch chain RS");
    for (dxil, path) in [(&piece0, &p0_path), (&piece1, &p1_path)] {
        let blob = std::fs::read(path).expect("read cached .chain.pso");
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(chain_rs.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
            CachedPSO: D3D12_CACHED_PIPELINE_STATE { pCachedBlob: blob.as_ptr().cast(), CachedBlobSizeInBytes: blob.len() },
            ..Default::default()
        };
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
            .expect("runtime dispatch_chain RS accepts offline .chain.pso");
        drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
        let got = unsafe { pso.GetCachedBlob() }.expect("cached blob");
        assert_eq!(unsafe { got.GetBufferSize() }, blob.len());
    }

    // A corrupt .chain.pso over the per-piece cap is removed and capped without rebuilding.
    std::fs::write(&p1_path, b"corrupt chain blob").expect("corrupt piece1 blob");
    pipelines.max_dxil = piece1.len() - 1;
    let reused_before = pipelines.reused.load(Ordering::Relaxed);
    pipelines.make(&compiled);
    assert!(!p1_path.exists(), "rejected over-cap .chain.pso should be removed");
    assert_eq!(pipelines.capped.load(Ordering::Relaxed), 1);
    if piece0.len() <= pipelines.max_dxil {
        assert_eq!(pipelines.reused.load(Ordering::Relaxed), reused_before + 1);
    }
}

#[test]
fn a_split_programs_chain_is_prepared_only_without_its_whole() {
    use super::chain_needed;
    assert!(!chain_needed(true, true), "the runtime takes the whole");
    assert!(chain_needed(true, false), "built but not kept: the runtime would not find it");
    assert!(chain_needed(false, false), "refused or over the cap");
    assert!(chain_needed(false, true), "a blob the build did not take");

    assert!(prepare_chain_fallback_roots(true, true, false).is_empty());
    assert!(prepare_chain_fallback_roots(true, true, true).is_empty());
    assert_eq!(prepare_chain_fallback_roots(true, false, false), &[PipelineRoot::DirectChain]);
    assert_eq!(
        prepare_chain_fallback_roots(true, false, true),
        &[PipelineRoot::DirectChain, PipelineRoot::IndirectChain],
    );
    assert_eq!(prepare_chain_fallback_roots(false, false, false), &[PipelineRoot::DirectChain]);
}

/// Startup preparation (`prepare_compiled_compute`) of a split program builds its whole once,
/// under the ABI root, and no chain; with the whole over the cap it builds the pieces instead.
#[test]
fn startup_preparation_builds_a_split_programs_whole_and_no_chain() {
    use super::{Pipelines, recomp};
    use crate::hle::d3d12x::real::driver_cache;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};
    let _serial = crate::shaders::pipeline_library::BUILD_TEST.lock().unwrap_or_else(|e| e.into_inner());

    struct Scratch(std::path::PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }
    if let Err(reason) = recomp::dxc::location() {
        recomp::runner::skip_test(&format!("no DXC: {reason}"));
        return;
    }
    let mut pipelines = match Pipelines::new() {
        Ok(pipelines) => pipelines,
        Err(reason) => {
            recomp::runner::skip_test(&format!("no D3D12 device: {reason}"));
            return;
        }
    };
    let compile = |src: &str| recomp::dxc::compile(src, "main", "cs_6_6", &[]).expect("DXC compile");
    let piece = |n: u32| compile(&format!(
        "RWByteAddressBuffer mem : register(u2); RWByteAddressBuffer sc : register(u0, space2); \
             cbuffer ch : register(b0, space2) {{ uint4 meta; }}; \
             [numthreads(1,1,1)] void main() {{ sc.Store(0, meta.w + {n}); mem.Store({}, meta.x); }}", n * 4));
    let (piece0, piece1) = (piece(1), piece(2));
    let whole = compile(
        "RWByteAddressBuffer mem : register(u2); \
             [numthreads(1,1,1)] void main() { \
             uint x = mem.Load(0); uint y = mem.Load(4); uint z = mem.Load(8); uint w = mem.Load(12); \
             mem.Store(0, x ^ y ^ z ^ w ^ 0x12345678u); mem.Store(4, (x + y) * (z + w) + 7u); \
             mem.Store(8, (x * 3u) ^ (y * 5u) ^ (z * 7u)); mem.Store(12, x + y + z + w); \
             uint a = mem.Load(16); uint b = mem.Load(20); uint c = mem.Load(24); uint d = mem.Load(28); \
             mem.Store(16, (a ^ x) * (b + y) + 11u); mem.Store(20, (c * 13u) ^ (d + z) ^ w); \
             mem.Store(24, (a + b + c + d) * 17u); mem.Store(28, (a * b) ^ (c * d) ^ 0x9e3779b9u); }",
    );
    let compiled = recomp::pso::Compiled {
        dispatch_chain: Some(Arc::new(crate::gpu::dxil::kernel::DispatchChain {
            pieces: vec![piece0.clone(), piece1.clone()],
            dwords_per_group: 4,
        })),
        dxil: whole.clone(),
        samplers: vec![],
        dispatch_remap: None,
    };
    let blobs = |dir: &std::path::Path| {
        let mut names: Vec<String> = std::fs::read_dir(dir).unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".pso"))
            .collect();
        names.sort();
        names
    };
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let scratch = |side: &str| {
        let dir = std::env::temp_dir().join(format!("ucl-prep-whole-{side}-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&dir).expect("scratch cache directory");
        Scratch(dir)
    };

    // the whole is built and kept: nothing else, an indirect dispatch included
    let scope = pipelines.scope;
    let kept = scratch("kept");
    pipelines.cache_dir = Some(kept.0.clone());
    pipelines.max_dxil = 0;
    for prewarm_indirect in [false, true] {
        pipelines.prepare_compiled_compute(&compiled, prewarm_indirect).expect("prepared");
        assert_eq!(
            blobs(&kept.0),
            [driver_cache::scoped_name_for_root(&whole, 0, false, &[], scope).unwrap()],
            "the whole only (indirect: {prewarm_indirect})"
        );
    }

    // the whole over the cap: the record is prepared with its pieces, and no whole is tried again
    let capped = scratch("capped");
    pipelines.cache_dir = Some(capped.0.clone());
    pipelines.max_dxil = piece0.len().max(piece1.len());
    assert!(whole.len() > pipelines.max_dxil);
    pipelines.prepare_compiled_compute(&compiled, false).expect("prepared with its chain");
    let mut want = vec![
        driver_cache::scoped_name_for_root(&piece0, 0, true, &[], scope).unwrap(),
        driver_cache::scoped_name_for_root(&piece1, 0, true, &[], scope).unwrap(),
    ];
    want.sort();
    assert_eq!(blobs(&capped.0), want, "the pieces only");

    // When `Whole` succeeds without a persisted disk blob (`Unknown` scope -> `on_disk == false`),
    // fallback prepares only the chain pieces and NEVER compiles `&program.dxil` a second time
    // under `DirectChain` or `IndirectChain`.
    pipelines.max_dxil = 0;
    pipelines.cache_dir = None;
    pipelines.scope = driver_cache::DriverCacheScope::Unknown;
    pipelines.native_creates.store(0, super::Ordering::Relaxed);
    pipelines.prepare_compiled_compute(&compiled, false).expect("prepared direct chain fallback");
    assert_eq!(
        pipelines.native_creates.load(super::Ordering::Relaxed),
        3,
        "must compile Whole once + 2 DirectChain pieces (not Whole twice)",
    );
    pipelines.native_creates.store(0, super::Ordering::Relaxed);
    pipelines.prepare_compiled_compute(&compiled, true).expect("prepared direct+indirect chain fallback");
    assert_eq!(
        pipelines.native_creates.load(super::Ordering::Relaxed),
        5,
        "must compile Whole once + 2 DirectChain + 2 IndirectChain pieces (not Whole 3x)",
    );
}

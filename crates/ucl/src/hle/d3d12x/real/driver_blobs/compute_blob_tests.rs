#![cfg(feature = "t-d3d12x-real")]
#[test]
fn recorded_split_selects_cached_whole_or_pieces() {
    use super::*;
    use crate::gpu::recomp::pso::{console_to_dxil_for, Stage};
    let Some(input) = std::env::var_os("UCL_SAMPLE_RUNTIME_COMPUTE") else { return };
    let cache = std::path::PathBuf::from(std::env::var_os("UCL_DXIL_CACHE").expect("private empty replay cache"));
    let mode = std::env::var("UCL_SAMPLE_CACHE_CASE").unwrap();
    assert_eq!(super::super::super::backend(), super::super::super::Backend::Real);
    let raw = device_raw();
    let code = std::fs::read(input).unwrap();
    let c = console_to_dxil_for(&code, Stage::Compute, 0, wave32_only(raw)).unwrap();
    assert!(c.dispatch_chain.is_some());
    let scope = driver_cache_scope(raw);
    let path = driver_cache::path_for_root_node(&c.dxil, 0, false, &c.samplers, 0, scope).unwrap();
    assert!(path.starts_with(&cache));
    assert_eq!(path.exists(), mode == "offline", "expected driver cache entry at {}", path.display());
    unsafe {
        let root = abi_rs_for(raw, &c.samplers).unwrap();
        let create: PsoFn = std::mem::transmute(orig_fn(raw, slot_of(raw, "CreateComputePipelineState")));
        let iid = pc_iid(Kind::PipelineState);
        match mode.as_str() {
            "hit" => {
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root), CS: bytecode(&c.dxil), ..Default::default()
                };
                let mut ptr = std::ptr::null_mut();
                assert!(create(raw, (&desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC).cast(), &iid, &mut ptr) >= 0);
                let blob = ID3D12PipelineState::from_raw(ptr).GetCachedBlob().unwrap();
                assert!(driver_cache::write(&path, std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize())));
            }
            "stale" => assert!(driver_cache::write(&path, b"invalid driver blob")),
            "miss" | "offline" => (),
            _ => panic!("unknown replay case"),
        }
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC { CS: bytecode(&code), ..Default::default() };
        let mut out = std::ptr::null_mut();
        let start = std::time::Instant::now();
        let hr = translated_compute_pso_once(raw, create, (&desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC).cast(), &iid, &mut out)
            .expect("recognized compute shader").expect("translated pipeline");
        assert!(hr >= 0 && !out.is_null());
        let whole = LAST_COMPUTE_RS.with(|s| s.get()) == root as usize;
        println!("RUNTIME_CACHE case={mode} whole={whole} elapsed_ms={:.2}", start.elapsed().as_secs_f64()*1000.);
        let expected_whole = matches!(mode.as_str(), "hit" | "offline");
        assert_eq!(whole, expected_whole);
        assert_eq!(path.exists(), expected_whole);
        drop(ID3D12PipelineState::from_raw(out));
    }
}

#[test]
fn a_blob_is_found_only_for_the_same_program_root_signature_and_flags_and_is_forgotten() {
    let dxil = vec![7u8; 1000];
    let key = super::compute_blob_key(&dxil, 0x1000, 0);
    assert_eq!(key, super::compute_blob_key(&dxil.clone(), 0x1000, 0));
    assert_eq!(key, super::compute_blob_key_for(&dxil, 0x1000, 0, 0));
    assert_ne!(key, super::compute_blob_key_for(&dxil, 0x1000, 0, 2));
    assert_ne!(key, super::compute_blob_key(&dxil, 0x2000, 0));
    assert_ne!(key, super::compute_blob_key(&dxil, 0x1000, 1));
    let mut other = dxil.clone();
    other[999] = 8;
    assert_ne!(key, super::compute_blob_key(&other, 0x1000, 0));
    {
        let mut g = super::COMPUTE_BLOBS.blobs.lock().unwrap();
        let (m, total) = g.get_or_insert_with(|| (super::HashMap::new(), 0));
        m.insert(key, std::sync::Arc::new(vec![1, 2, 3]));
        *total += 3;
    }
    assert_eq!(super::compute_blob(key).as_deref().map(|v| v.len()), Some(3));
    super::forget_compute_blob(key);
    let guard = super::COMPUTE_BLOBS.blobs.lock().unwrap();
    let (map, total) = guard.as_ref().unwrap();
    assert!(!map.contains_key(&key));
    assert_eq!(*total, map.values().map(|blob| blob.len()).sum::<usize>());
}

#[test]
fn delayed_rejection_cannot_remove_a_replacement_generation() {
    let cache = std::sync::Arc::new(super::DriverBlobs::new());
    assert!(cache.reserve(7u64));
    cache.finish(7, Some(std::sync::Arc::new(b"old".to_vec())), 32, false);
    let old = cache.get(7).unwrap();
    let release = std::sync::Arc::new(std::sync::Barrier::new(2));
    let worker = {
        let (cache, release, old) = (cache.clone(), release.clone(), old.clone());
        std::thread::spawn(move || {
            release.wait();
            cache.forget_if(7, &old)
        })
    };

    // Another rejection removes the old value and a builder publishes its replacement
    // before the delayed driver call reports its result.
    cache.forget(7);
    assert!(cache.reserve(7));
    let fresh = std::sync::Arc::new(b"fresh".to_vec());
    cache.finish(7, Some(fresh.clone()), 32, false);
    release.wait();
    assert!(!worker.join().unwrap());
    assert!(std::sync::Arc::ptr_eq(&cache.get(7).unwrap(), &fresh));
    assert!(cache.forget_if(7, &fresh), "the exact generation remains invalidatable");
}

#[test]
fn concurrent_disk_admission_counts_one_exact_generation() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let cache = std::sync::Arc::new(super::DriverBlobs::new());
    let blob = std::sync::Arc::new(b"accepted".to_vec());
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(9));
    let admitted = std::sync::Arc::new(AtomicUsize::new(0));
    let threads: Vec<_> = (0..8).map(|_| {
        let (cache, blob, barrier, admitted) =
            (cache.clone(), blob.clone(), barrier.clone(), admitted.clone());
        std::thread::spawn(move || {
            barrier.wait();
            if cache.admit(11u64, blob, 32) {
                admitted.fetch_add(1, Ordering::Relaxed);
            }
        })
    }).collect();
    barrier.wait();
    for thread in threads {
        thread.join().unwrap();
    }

    assert_eq!(admitted.load(Ordering::Relaxed), 1);
    let accepted = cache.get(11).unwrap();
    assert!(std::sync::Arc::ptr_eq(&accepted, &blob));
    assert_eq!(cache.blobs.lock().unwrap().as_ref().unwrap().1, blob.len());
    let other = std::sync::Arc::new(b"other".to_vec());
    assert!(!cache.forget_if(11, &other));
    assert_eq!(cache.blobs.lock().unwrap().as_ref().unwrap().1, blob.len());
    assert!(cache.forget_if(11, &accepted));
    assert_eq!(cache.blobs.lock().unwrap().as_ref().unwrap().1, 0);
    assert!(cache.reserve(11), "exact invalidation also releases persisted ownership");
    cache.finish(11, None, 32, false);
}

/// A small program's slow build keeps its blob on disk (not in memory: `COMPUTE_BLOB_MIN_DXIL`);
/// its quick build keeps none. A small program without its file is compiled again in every
/// run, at its first bind (a retail title's thread spent 228 ms in the driver on one of 4 KB).
#[test]
fn a_small_programs_slow_build_keeps_its_blob_on_disk() {
    let ms = std::time::Duration::from_millis;
    let dir = std::env::temp_dir().join(format!("ucl-driver-cache-small-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let (slow, quick) = (dir.join("small-slow.pso"), dir.join("small-quick.pso"));
    let cache = super::DriverBlobs::new();
    let kept = super::keep_driver_blob_at(&cache, 1 << 20, 1u64, 4392, Some(&slow), ms(228), ms(20), || Some(b"small".to_vec()));
    assert_eq!(kept.as_deref().map(Vec::as_slice), Some(b"small".as_slice()));
    assert_eq!(std::fs::read(&slow).ok().as_deref(), Some(b"small".as_slice()), "228 ms for 4 KB of DXIL: kept on disk");
    if !super::driver_cache::keep_fixtures() {
        assert!(cache.get(1).is_none(), "and not in memory");
        super::keep_driver_blob_at(&cache, 1 << 20, 2u64, 4392, Some(&quick), ms(5), ms(20), || panic!("a quick small build keeps nothing"));
        assert!(!quick.exists());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn active_builder_wins_over_disk_admission() {
    let cache = super::DriverBlobs::new();
    assert!(cache.reserve(5u64));
    assert!(!cache.admit(5, std::sync::Arc::new(b"disk".to_vec()), 32));
    let built = std::sync::Arc::new(b"built".to_vec());
    cache.finish(5, Some(built.clone()), 32, false);
    let kept = cache.get(5).unwrap();
    assert!(std::sync::Arc::ptr_eq(&kept, &built));
    assert_eq!(cache.blobs.lock().unwrap().as_ref().unwrap().1, built.len());
}

#[test]
fn driver_blob_ram_limit_scales_for_16gib_ram_wine_and_env_override() {
    use super::*;
    const GIB: u64 = 1 << 30;
    // <= 16 GiB native Windows scales compute to 96 MiB and graphics to 64 MiB.
    assert_eq!(driver_blob_ram_limit_for(COMPUTE_BLOBS_MAX, false, Some(16 * GIB), None), COMPUTE_BLOBS_LOW_RAM_CAP);
    assert_eq!(driver_blob_ram_limit_for(GRAPHICS_BLOBS_MAX, false, Some(16 * GIB), None), GRAPHICS_BLOBS_LOW_RAM_CAP);
    assert_eq!(driver_blob_ram_limit_for(COMPUTE_BLOBS_MAX, false, Some(15 * GIB), None), COMPUTE_BLOBS_LOW_RAM_CAP);
    assert_eq!(driver_blob_ram_limit_for(1024, false, Some(16 * GIB), None), 1024);
    // > 16 GiB or unknown RAM keeps full 512 + 256 MiB limits.
    assert_eq!(driver_blob_ram_limit_for(COMPUTE_BLOBS_MAX, false, Some(16 * GIB + 1), None), COMPUTE_BLOBS_MAX);
    assert_eq!(driver_blob_ram_limit_for(GRAPHICS_BLOBS_MAX, false, Some(32 * GIB), None), GRAPHICS_BLOBS_MAX);
    assert_eq!(driver_blob_ram_limit_for(COMPUTE_BLOBS_MAX, false, None, None), COMPUTE_BLOBS_MAX);
    assert_eq!(driver_blob_ram_limit_for(GRAPHICS_BLOBS_MAX, false, Some(0), None), GRAPHICS_BLOBS_MAX);
    // Wine always caps at 32 MiB regardless of physical RAM.
    assert_eq!(driver_blob_ram_limit_for(COMPUTE_BLOBS_MAX, true, Some(32 * GIB), None), DRIVER_BLOBS_WINE_CAP);
    assert_eq!(driver_blob_ram_limit_for(GRAPHICS_BLOBS_MAX, true, Some(16 * GIB), None), DRIVER_BLOBS_WINE_CAP);
    // Explicit env override wins over both low-RAM and Wine caps (and ignores 0/invalid).
    assert_eq!(driver_blob_ram_limit_for(COMPUTE_BLOBS_MAX, false, Some(16 * GIB), Some("512")), 512 << 20);
    assert_eq!(driver_blob_ram_limit_for(GRAPHICS_BLOBS_MAX, true, Some(16 * GIB), Some("128")), 128 << 20);
    assert_eq!(driver_blob_ram_limit_for(COMPUTE_BLOBS_MAX, false, Some(16 * GIB), Some("0")), COMPUTE_BLOBS_LOW_RAM_CAP);
    assert_eq!(driver_blob_ram_limit_for(COMPUTE_BLOBS_MAX, false, Some(16 * GIB), Some("bad")), COMPUTE_BLOBS_LOW_RAM_CAP);
}

#[test]
fn compute_blob_key_changes_with_generation() {
    let dxil = b"compute-dxil-payload";
    let generation = super::driver_cache::GENERATION;
    let cur = super::compute_blob_key_for(dxil, 0x1000, 0, 0);
    assert_eq!(cur, super::compute_blob_key_for_gen(dxil, 0x1000, 0, 0, generation));
    assert_ne!(cur, super::compute_blob_key_for_gen(dxil, 0x1000, 0, 0, generation + 1));
}

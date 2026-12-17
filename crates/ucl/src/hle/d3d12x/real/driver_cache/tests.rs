#![cfg(feature = "t-d3d12x-real")]
use super::*;

fn load_bytes(p: &Path) -> Option<Vec<u8>> {
    load(p).map(|b| b.bytes().to_vec())
}

struct Directory(PathBuf);
impl Drop for Directory {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}

#[test]
fn a_slow_blob_is_saved_after_the_memory_cache_fills() {
    use super::super::{keep_driver_blob, DriverBlobs, COMPUTE_BLOB_MIN_DXIL};
    let dir = std::env::temp_dir().join(format!("ucl-driver-cache-full-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let _directory = Directory(dir.clone());
    let path = dir.join("late.pso");
    let cache = DriverBlobs::new();
    keep_driver_blob(&cache, 4, 1u64, COMPUTE_BLOB_MIN_DXIL, None, KEEP, || Some(b"full".to_vec()));
    keep_driver_blob(&cache, 4, 2u64, COMPUTE_BLOB_MIN_DXIL, Some(&path), KEEP, || Some(b"late".to_vec()));
    let guard = cache.blobs.lock().unwrap();
    let (map, total) = guard.as_ref().unwrap();
    assert_eq!((map.len(), *total), (1, 4));
    assert_eq!(map[&1].as_slice(), b"full");
    drop(guard);
    assert_eq!(load_bytes(&path).as_deref(), Some(b"late".as_slice()));
}

#[test]
fn concurrent_same_key_builders_publish_only_the_reserved_result() {
    use super::super::{keep_driver_blob, DriverBlobs, COMPUTE_BLOB_MIN_DXIL};
    use std::sync::atomic::{AtomicUsize, Ordering};
    let dir = std::env::temp_dir().join(format!("ucl-driver-cache-race-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let _directory = Directory(dir.clone());
    let path = dir.join("same.pso");
    let cache = Arc::new(DriverBlobs::new());
    let entered = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    let reads = Arc::new(AtomicUsize::new(0));
    let worker = {
        let (cache, entered, release, reads, path) = (cache.clone(), entered.clone(), release.clone(), reads.clone(), path.clone());
        std::thread::spawn(move || keep_driver_blob(&cache, 0, 7u64, COMPUTE_BLOB_MIN_DXIL, Some(&path), KEEP, || {
            reads.fetch_add(1, Ordering::Relaxed);
            entered.wait();
            release.wait();
            Some(b"reserved".to_vec())
        }))
    };
    entered.wait();
    keep_driver_blob(&cache, 0, 7u64, COMPUTE_BLOB_MIN_DXIL, Some(&path), KEEP * 2, || {
        reads.fetch_add(1, Ordering::Relaxed);
        Some(b"duplicate".to_vec())
    });
    release.wait();
    worker.join().unwrap();
    assert_eq!(reads.load(Ordering::Relaxed), 1);
    assert_eq!(load_bytes(&path).as_deref(), Some(b"reserved".as_slice()));
    // The cap refused RAM admission, but a later duplicate still cannot replace the
    // generation whose own duration and bytes were published.
    keep_driver_blob(&cache, 0, 7u64, COMPUTE_BLOB_MIN_DXIL, Some(&path), KEEP * 3,
        || Some(b"later".to_vec()));
    assert_eq!(load_bytes(&path).as_deref(), Some(b"reserved".as_slice()));
}

#[test]
fn different_memory_keys_cannot_race_the_same_disk_path() {
    use super::super::{keep_driver_blob, DriverBlobs, COMPUTE_BLOB_MIN_DXIL};
    let dir = std::env::temp_dir().join(format!("ucl-driver-cache-path-race-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let _directory = Directory(dir.clone());
    let path = dir.join("shared.pso");
    let cache = Arc::new(DriverBlobs::new());
    let entered = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    let worker = {
        let (cache, entered, release, path) = (cache.clone(), entered.clone(), release.clone(), path.clone());
        std::thread::spawn(move || keep_driver_blob(&cache, 0, 1u64, COMPUTE_BLOB_MIN_DXIL, Some(&path), KEEP, || {
            entered.wait();
            release.wait();
            Some(b"path owner".to_vec())
        }))
    };
    entered.wait();
    keep_driver_blob(&cache, 0, 2u64, COMPUTE_BLOB_MIN_DXIL, Some(&path), KEEP,
        || Some(b"contender".to_vec()));
    release.wait();
    worker.join().unwrap();
    assert_eq!(load_bytes(&path).as_deref(), Some(b"path owner".as_slice()));
}

#[test]
fn capture_failure_can_retry_and_rejection_can_replace_the_generation() {
    use super::super::{keep_driver_blob, DriverBlobs, COMPUTE_BLOB_MIN_DXIL};
    let dir = std::env::temp_dir().join(format!("ucl-driver-cache-retry-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let _directory = Directory(dir.clone());
    let path = dir.join("retry.pso");
    let cache = DriverBlobs::new();
    keep_driver_blob(&cache, 0, 9u64, COMPUTE_BLOB_MIN_DXIL, Some(&path), KEEP, || None);
    keep_driver_blob(&cache, 0, 9u64, COMPUTE_BLOB_MIN_DXIL, Some(&path), KEEP, || Some(b"old".to_vec()));
    assert_eq!(load_bytes(&path).as_deref(), Some(b"old".as_slice()));
    cache.forget(9);
    keep_driver_blob(&cache, 0, 9u64, COMPUTE_BLOB_MIN_DXIL, Some(&path), KEEP, || Some(b"fresh".to_vec()));
    assert_eq!(load_bytes(&path).as_deref(), Some(b"fresh".as_slice()));
}

#[test]
fn a_duplicate_duration_is_not_charged_to_an_existing_blob() {
    use super::super::{keep_driver_blob, DriverBlobs, COMPUTE_BLOB_MIN_DXIL};
    let dir = std::env::temp_dir().join(format!("ucl-driver-cache-duration-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let _directory = Directory(dir.clone());
    let path = dir.join("duration.pso");
    let cache = DriverBlobs::new();
    keep_driver_blob(&cache, 16, 3u64, COMPUTE_BLOB_MIN_DXIL, None, KEEP, || Some(b"first".to_vec()));
    keep_driver_blob(&cache, 16, 3u64, COMPUTE_BLOB_MIN_DXIL, Some(&path), KEEP * 2,
        || panic!("an existing blob must not be recaptured"));
    assert!(!path.exists(), "another builder's duration must not persist the first builder's bytes");
}

#[test]
fn a_file_is_named_after_its_dxil_and_flags() {
    assert_eq!(name(b"abc", 0), name(b"abc", 0));
    assert_ne!(name(b"abc", 0), name(b"abd", 0));
    assert_ne!(name(b"abc", 0), name(b"abc", 1));
    // (the length is in the name: two programs of one hash and different lengths differ)
    assert!(name(&[0u8; 0x1234], 2).ends_with("-1234-2.pso"));
    assert_eq!(name_for(b"abc", 0, false), name(b"abc", 0));
    assert_ne!(name_for(b"abc", 0, true), name_for(b"abc", 0, false));
    assert!(name_for(&[0u8; 0x1234], 2, true).ends_with("-1234-2.chain.pso"));
}

/// A graphics pipeline's file follows its description's key, the adapter and driver and
/// the window count, and the same inputs name the same file in every run (a fixed hash,
/// none seeded per process).
#[test]
fn a_graphics_file_follows_its_key_adapter_driver_and_windows() {
    let (key, driver) = ((0x0123_4567_89ab_cdef, 0x4_0000), 0x10de_2b85);
    let h = graphics_file_hash(key, driver, 16);
    assert_eq!(h, 0xe746_89e3_e546_4244, "the hash of a run before (GENERATION={GENERATION})");
    assert_ne!(h, graphics_file_hash((key.0 ^ 1, key.1), driver, 16), "another description or DXIL");
    assert_ne!(h, graphics_file_hash((key.0, key.1 + 1), driver, 16), "another DXIL size");
    assert_ne!(h, graphics_file_hash(key, driver + 1, 16), "another adapter or driver");
    assert_ne!(h, graphics_file_hash(key, driver, 4), "another window count");
}

#[test]
fn static_sampler_root_signatures_have_distinct_compatible_names() {
    let wrap = ([0, 0, 0, 0], false);
    let clamp_u = ([2, 0, 0, 0], false);
    let comparison = (wrap.0, true);
    let file = |chained, samplers: &[StaticSampler]| name_for_root(b"same dxil", 0, chained, samplers);

    assert_eq!(file(false, &[]), name_for(b"same dxil", 0, false), "empty sampler cache compatibility");
    assert_eq!(file(true, &[]), name_for(b"same dxil", 0, true), "empty chain cache compatibility");
    assert_ne!(file(false, &[]), file(false, &[wrap]));
    assert_ne!(file(false, &[wrap]), file(false, &[clamp_u]));
    assert_ne!(file(false, &[wrap]), file(false, &[comparison]));
    assert_ne!(file(false, &[wrap, clamp_u]), file(false, &[clamp_u, wrap]));
    assert_ne!(file(false, &[wrap]), file(true, &[wrap]));
}

#[test]
fn linked_adapter_nodes_have_distinct_compatible_names() {
    let legacy = name_for_root(b"same dxil", 3, false, &[]);
    assert_eq!(legacy, name_for_root_node(b"same dxil", 3, false, &[], 0));
    assert_ne!(legacy, name_for_root_node(b"same dxil", 3, false, &[], 2));
    assert_ne!(
        name_for_root_node(b"same dxil", 3, false, &[], 1),
        name_for_root_node(b"same dxil", 3, false, &[], 2)
    );
}

#[test]
fn direct_and_indirect_chain_roots_have_distinct_compatible_names() {
    let direct = name_for_chain_root_node(b"same dxil", 3, ChainRoot::DirectConstants, &[], 0);
    assert_eq!(direct, name_for_root_node(b"same dxil", 3, true, &[], 0));
    assert_ne!(direct, name_for_chain_root_node(b"same dxil", 3, ChainRoot::IndirectCbv, &[], 0));
    assert!(name_for_chain_root_node(b"same dxil", 3, ChainRoot::IndirectCbv, &[], 0)
        .ends_with(".indirect-chain.pso"));
}

#[test]
fn disk_blobs_default_off_only_for_amd_and_can_be_overridden() {
    assert!(reference_blob_vendor(0x1002));
    assert!(!reference_blob_vendor(0x10de)); // NVIDIA
    assert!(!reference_blob_vendor(0x8086)); // Intel
    assert!(!reference_blob_vendor(0x1414)); // WARP

    assert!(!enabled_with(None, true));
    assert!(enabled_with(None, false));
    assert!(enabled_with(configured(Some("1")), true));
    assert!(!enabled_with(configured(Some(" 0 ")), false));
    assert_eq!(configured(None), None);
}

#[test]
fn a_kept_blob_is_read_back_and_a_refused_one_is_dropped() {
    let dir = std::env::temp_dir().join(format!("ucl-driver-cache-test-{}", std::process::id()));
    let p = dir.join("driver").join(name(b"program", 0));
    assert_eq!(load_bytes(&p), None, "nothing kept yet");
    assert!(!write(&p, &[]), "an empty blob is not kept");
    keep(&p, &[1, 2, 3], std::time::Duration::from_millis(2));
    assert_eq!(load_bytes(&p), None, "a build below COMPUTE_KEEP is not kept");
    keep(&p, &[1, 2, 3], std::time::Duration::from_secs(1));
    assert_eq!(load_bytes(&p).as_deref(), Some(&[1u8, 2, 3][..]));
    // no half file under the temporary name
    assert_eq!(std::fs::read_dir(p.parent().unwrap()).unwrap().count(), 1);
    // the driver took the blob: it stays; it refused it: gone, the program is compiled again
    note(true, load(&p));
    assert!(p.exists());
    note(false, load(&p));
    assert_eq!(load_bytes(&p), None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_older_process_cannot_remove_a_replacement_blob() {
    const CHILD: &str = "UCL_DRIVER_CACHE_REPLACEMENT_CHILD";
    let bytes = b"same bytes in both generations";
    if let Some(path) = std::env::var_os(CHILD) {
        assert!(write(&PathBuf::from(path), bytes), "replace the still-open old generation directly");
        return;
    }
    let dir = std::env::temp_dir().join(format!("ucl-driver-cache-replace-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let _directory = Directory(dir.clone());
    let p = dir.join("program.pso");
    // Identical bytes make pathname/content comparisons unable to distinguish the two
    // generations: the open file object is the identity that must protect the second.
    assert!(write(&p, bytes));
    let delayed_reader = load(&p).unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "hle::d3d12x::real::driver_cache::tests::an_older_process_cannot_remove_a_replacement_blob", "--nocapture"])
        .env(CHILD, &p)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "replacement process failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(delayed_reader.invalidate(), "the old generation can be disposed through its handle");
    assert_eq!(load_bytes(&p).as_deref(), Some(bytes.as_slice()));
}

#[test]
fn a_blob_without_delete_access_fails_closed() {
    let loaded = LoadedBlob { bytes: Arc::new(vec![1]), file: None };
    assert!(!loaded.invalidate());
}

#[test]
fn unsupported_posix_disposition_falls_back_to_exact_handle_deletion() {
    use windows_sys::Win32::Storage::FileSystem::{FileDispositionInfo, FileDispositionInfoEx};
    let mut classes = Vec::new();
    assert!(set_disposition_with(|class, _, _| {
        classes.push(class);
        class == FileDispositionInfo
    }));
    assert_eq!(classes, [FileDispositionInfoEx, FileDispositionInfo]);
}

#[test]
fn a_cache_symlink_never_disposes_its_target() {
    use std::os::windows::fs::symlink_file;
    let dir = std::env::temp_dir().join(format!("ucl-driver-cache-link-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let _directory = Directory(dir.clone());
    let target = dir.join("outside.pso");
    let link = dir.join("cache.pso");
    std::fs::write(&target, b"not the cache entry").unwrap();
    if symlink_file(&target, &link).is_err() {
        return; // creating symlinks can require Developer Mode or an elevated token
    }
    if let Some(loaded) = load(&link) {
        let _ = loaded.invalidate();
    }
    assert_eq!(std::fs::read(&target).unwrap(), b"not the cache entry");
}

/// A compute build of 5 ms or more keeps its file; other pipelines use 15 ms.
/// `UCL_PSO_DISK_CACHE_COMPUTE_MIN_MS` overrides compute alone, taking precedence over
/// `UCL_PSO_DISK_CACHE_MIN_MS`.
#[test]
fn a_compute_build_of_a_tenth_of_a_second_keeps_its_file() {
    let ms = std::time::Duration::from_millis;
    assert_eq!(keep_threshold_of(None, COMPUTE_KEEP), ms(5));
    assert_eq!(keep_threshold_of(None, KEEP), ms(15));
    assert_eq!(keep_threshold_of(Some(" 100 "), COMPUTE_KEEP), ms(100));
    assert_eq!(keep_threshold_of(Some("0"), KEEP), ms(0));
    assert_eq!(keep_threshold_of(Some("soon"), COMPUTE_KEEP), ms(5));
    assert_eq!(compute_keep_threshold_of(None, None, COMPUTE_KEEP), ms(5));
    assert_eq!(compute_keep_threshold_of(None, Some("12"), COMPUTE_KEEP), ms(12));
    assert_eq!(compute_keep_threshold_of(Some(" 8 "), Some("12"), COMPUTE_KEEP), ms(8));
    assert_eq!(compute_keep_threshold_of(Some("bad"), Some("12"), COMPUTE_KEEP), ms(12));
    assert_eq!(compute_keep_threshold_of(Some("bad"), Some("bad"), COMPUTE_KEEP), ms(5));
    assert_eq!(compute_keep_threshold_of(Some("0"), Some("20"), COMPUTE_KEEP), ms(0));
    let dir = std::env::temp_dir().join(format!("ucl-driver-cache-compute-{}", std::process::id()));
    let _directory = Directory(dir.clone());
    let p = dir.join("driver").join(name(b"small program", 0));
    keep(&p, &[4, 5, 6], ms(4));
    assert_eq!(load_bytes(&p), None, "a 4 ms compute build stays below COMPUTE_KEEP");
    keep(&p, &[4, 5, 6], ms(5));
    assert_eq!(load_bytes(&p).as_deref(), Some(&[4u8, 5, 6][..]), "a 5 ms compute build is kept");
}

#[test]
fn an_overlapping_writer_cannot_modify_the_published_blob() {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!("ucl-driver-cache-overlap-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let _directory = Directory(dir.clone());
    let p = dir.join("program.pso");
    // Another writer, paused after the production staging-file creation step.
    let (_other_tmp, mut other) = create_staging_file(&p).unwrap();
    let complete = b"complete second blob";
    assert!(write(&p, complete));
    assert_eq!(load_bytes(&p).as_deref(), Some(complete.as_slice()));
    // Resuming the older writer must not change a file already published by this
    // invocation, even when the older payload is shorter than the newer one.
    other.write_all(b"old").unwrap();
    assert_eq!(load_bytes(&p).as_deref(), Some(complete.as_slice()), "published bytes must not alias another writer's staging file");
}

#[test]
fn an_abandoned_staging_file_is_skipped_and_preserved() {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!("ucl-driver-cache-stale-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let _directory = Directory(dir.clone());
    let p = dir.join("program.pso");
    let occupied = p.with_extension(format!("tmp{}-0", std::process::id()));
    std::fs::write(&occupied, b"not ours").unwrap();
    let next = AtomicU64::new(0);
    let (tmp, mut file) = create_staging_file_with(&p, &next).unwrap();
    assert_eq!(next.load(Ordering::Relaxed), 2, "the occupied candidate was passed over");
    assert_ne!(tmp, occupied);
    file.write_all(b"ours").unwrap();
    drop(file);
    std::fs::rename(&tmp, &p).unwrap();
    assert_eq!(load_bytes(&p).as_deref(), Some(b"ours".as_slice()));
    assert_eq!(std::fs::read(&occupied).unwrap(), b"not ours");
}

#[test]
fn classify_blob_hash_distinguishes_same_diff_and_unreadable() {
    let supplied = b"driver-blob-v1";
    let expected_hash = crate::gpu::shader::fnv64(supplied);
    assert_eq!(
        classify_blob_hash(supplied, Some(b"driver-blob-v1")),
        BlobHashCheck::Same { len: supplied.len(), hash: expected_hash }
    );
    assert_eq!(
        classify_blob_hash(supplied, Some(b"driver-blob-v2")),
        BlobHashCheck::Diff {
            supplied_len: supplied.len(),
            supplied_hash: expected_hash,
            result_len: 14,
            result_hash: crate::gpu::shader::fnv64(b"driver-blob-v2"),
        }
    );
    assert_eq!(
        classify_blob_hash(supplied, None),
        BlobHashCheck::Unreadable { supplied_len: supplied.len(), supplied_hash: expected_hash }
    );
}

#[test]
fn driver_cache_names_and_graphics_hashes_change_with_generation() {
    let sampler = ([2 | (2 << 3) | (2 << 6), 0x00FF_F000, 1 << 26, 0], false);
    let scope = DriverCacheScope::WindowsD3d12 { adapter_driver: 0x10de_2b85, agility_sdk: Some(614) };
    let digest = scope.digest().expect("known scope digest");
    for (samplers, ext) in [(&[][..], "pso"), (&[sampler][..], "pso"), (&[][..], "chain.pso"), (&[sampler][..], "indirect-chain.pso")] {
        let cur = name_for_root_node_with_ext_gen(b"same dxil", 0, samplers, 0, ext, GENERATION);
        let next = name_for_root_node_with_ext_gen(b"same dxil", 0, samplers, 0, ext, GENERATION + 1);
        assert_ne!(cur, next, "bumping GENERATION must change driver-blob filename ({ext})");
        assert!(cur.starts_with(&format!("g{:x}-", GENERATION)));
        assert!(cur.ends_with(&format!(".{ext}")));

        let scoped_cur = name_for_root_node_with_ext_and_scope_gen(b"same dxil", 0, samplers, 0, ext, Some(digest), GENERATION);
        let scoped_next = name_for_root_node_with_ext_and_scope_gen(b"same dxil", 0, samplers, 0, ext, Some(digest), GENERATION + 1);
        assert_ne!(scoped_cur, scoped_next, "bumping GENERATION must change scoped driver-blob filename ({ext})");
        assert!(scoped_cur.starts_with(&format!("g{:x}-", GENERATION)));
        assert!(scoped_cur.ends_with(&format!("-s{digest:016x}.{ext}")));
    }

    let g_cur = graphics_name_for_gen(0x1234_5678, 0x400, GENERATION);
    let g_next = graphics_name_for_gen(0x1234_5678, 0x400, GENERATION + 1);
    assert_eq!(g_cur, graphics_name(0x1234_5678, 0x400));
    assert!(g_cur.starts_with(&format!("gfx-g{:x}-", GENERATION)));
    assert_ne!(g_cur, g_next);

    let (key, driver) = ((0x0123_4567_89ab_cdef, 0x4_0000), 0x10de_2b85);
    assert_eq!(graphics_file_hash(key, driver, 16), graphics_file_hash_for_gen(key, driver, 16, GENERATION));
    assert_ne!(
        graphics_file_hash_for_gen(key, driver, 16, GENERATION),
        graphics_file_hash_for_gen(key, driver, 16, GENERATION + 1),
    );
}

#[test]
fn distinct_driver_cache_scopes_produce_isolated_keys_and_disk_entries() {
    let dxil = b"identical-portable-dxil-payload";
    let win_inbox = DriverCacheScope::WindowsD3d12 { adapter_driver: 0x10de_0001, agility_sdk: None };
    let win_agility_614 = DriverCacheScope::WindowsD3d12 { adapter_driver: 0x10de_0001, agility_sdk: Some(614) };
    let win_agility_615 = DriverCacheScope::WindowsD3d12 { adapter_driver: 0x10de_0001, agility_sdk: Some(615) };
    let win_other_driver = DriverCacheScope::WindowsD3d12 { adapter_driver: 0x10de_0002, agility_sdk: Some(614) };
    let wine_a = DriverCacheScope::WineVkd3d { adapter_driver: 0x10de_0001, runtime_id: 0xaaaa_1111 };
    let wine_b = DriverCacheScope::WineVkd3d { adapter_driver: 0x10de_0001, runtime_id: 0xbbbb_2222 };

    let scopes = [win_inbox, win_agility_614, win_agility_615, win_other_driver, wine_a, wine_b];
    let mut digests = std::collections::HashSet::new();
    let mut compute_names = std::collections::HashSet::new();
    let mut direct_chain_names = std::collections::HashSet::new();
    let mut indirect_chain_names = std::collections::HashSet::new();
    let mut graphics_hashes = std::collections::HashSet::new();

    for scope in scopes {
        assert!(scope.is_known());
        let d = scope.digest().expect("known scope has digest");
        assert!(digests.insert(d), "distinct scopes must produce distinct digests");

        let cs = scoped_name_for_root(dxil, 0, false, &[], scope).expect("scoped compute name");
        assert!(cs.ends_with(".pso") && !cs.starts_with("gfx-"));
        assert_eq!(cs, scoped_name_for_root_node(dxil, 0, false, &[], 1, scope).unwrap());
        assert!(compute_names.insert(cs));

        let direct = scoped_name_for_chain_root_node(dxil, 0, ChainRoot::DirectConstants, &[], 0, scope).unwrap();
        assert!(direct.ends_with(".chain.pso") && !direct.starts_with("gfx-"));
        assert!(direct_chain_names.insert(direct));

        let indirect = scoped_name_for_chain_root_node(dxil, 0, ChainRoot::IndirectCbv, &[], 0, scope).unwrap();
        assert!(indirect.ends_with(".indirect-chain.pso") && !indirect.starts_with("gfx-"));
        assert!(indirect_chain_names.insert(indirect));

        let gfx = graphics_file_hash_for_scope((0x0123_4567_89ab_cdef, 0x4000), scope, 16).unwrap();
        assert!(graphics_name(gfx, 0x4000).starts_with("gfx-"));
        assert!(graphics_hashes.insert(gfx));
    }

    // Disk isolation: writing the same DXIL under two scopes yields two independent files.
    let dir = std::env::temp_dir().join(format!("ucl-driver-cache-scope-iso-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _directory = Directory(dir.clone());

    let p_a = dir.join(scoped_name_for_root(dxil, 0, false, &[], win_agility_614).unwrap());
    let p_b = dir.join(scoped_name_for_root(dxil, 0, false, &[], wine_a).unwrap());
    assert_ne!(p_a, p_b);

    assert!(write(&p_a, b"windows-driver-blob"));
    assert!(write(&p_b, b"wine-vkd3d-driver-blob"));
    assert_eq!(load_scoped(&p_a, win_agility_614).unwrap().bytes(), b"windows-driver-blob");
    assert_eq!(load_scoped(&p_b, wine_a).unwrap().bytes(), b"wine-vkd3d-driver-blob");

    // Invalidating one scope's blob never removes or alters the other scope's entry.
    assert!(load_scoped(&p_a, win_agility_614).unwrap().invalidate());
    assert_eq!(load_scoped(&p_a, win_agility_614).map(|b| b.bytes().to_vec()), None);
    assert_eq!(load_scoped(&p_b, wine_a).unwrap().bytes(), b"wine-vkd3d-driver-blob");
}

#[test]
fn unknown_driver_cache_scope_bypasses_key_path_and_disk_load() {
    let dxil = b"dxil-under-unknown-scope";
    let unknown = DriverCacheScope::Unknown;
    assert!(!unknown.is_known());
    assert_eq!(unknown.digest(), None);

    assert_eq!(scoped_name_for_root(dxil, 0, false, &[], unknown), None);
    assert_eq!(scoped_name_for_root_node(dxil, 0, true, &[], 0, unknown), None);
    assert_eq!(scoped_name_for_chain_root_node(dxil, 0, ChainRoot::DirectConstants, &[], 0, unknown), None);
    assert_eq!(scoped_name_for_chain_root_node(dxil, 0, ChainRoot::IndirectCbv, &[], 0, unknown), None);

    assert_eq!(path(dxil, 0, unknown), None);
    assert_eq!(path_for(dxil, 0, true, unknown), None);
    assert_eq!(path_for_root(dxil, 0, false, &[], unknown), None);
    assert_eq!(path_for_root_node(dxil, 0, false, &[], 0, unknown), None);
    assert_eq!(path_for_chain_root_node(dxil, 0, ChainRoot::DirectConstants, &[], 0, unknown), None);
    assert_eq!(graphics_file_hash_for_scope((0x1234, 64), unknown, 4), None);
    assert_eq!(graphics_path_for_scope((0x1234, 64), unknown, 4), None);
    assert_eq!(graphics_path_with_scope_digest(0x1234, 64, unknown), None);

    // Even given an existing blob file on disk, `load_scoped` with `Unknown` refuses import.
    let dir = std::env::temp_dir().join(format!("ucl-driver-cache-unknown-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _directory = Directory(dir.clone());
    let file = dir.join("unscoped-test.pso");
    assert!(write(&file, b"existing-blob"));

    let known = DriverCacheScope::WindowsD3d12 { adapter_driver: 0x10de_1234, agility_sdk: Some(614) };
    assert!(load_scoped(&file, unknown).is_none());
    assert_eq!(load_scoped(&file, known).unwrap().bytes(), b"existing-blob");
}

#[test]
fn blob_outcome_telemetry_tracks_accepted_hresult_buckets_cold_misses_and_origins() {
    use crate::util::{E_FAIL, E_INVALIDARG, E_OUTOFMEMORY};

    assert_eq!(BlobRefusalBucket::from_hr(E_INVALIDARG), BlobRefusalBucket::InvalidArg);
    assert_eq!(BlobRefusalBucket::from_hr(D3D12_ERROR_ADAPTER_NOT_FOUND), BlobRefusalBucket::AdapterNotFound);
    assert_eq!(BlobRefusalBucket::from_hr(D3D12_ERROR_DRIVER_VERSION_MISMATCH), BlobRefusalBucket::DriverVersionMismatch);
    assert_eq!(BlobRefusalBucket::from_hr(E_OUTOFMEMORY), BlobRefusalBucket::Other);
    assert_eq!(BlobRefusalBucket::from_hr(E_FAIL), BlobRefusalBucket::Other);

    let telemetry = BlobTelemetry::new();
    let empty = telemetry.snapshot();
    assert_eq!(empty.total_events(), 0);
    assert_eq!(empty.format_summary(), None);

    // Demand outcomes
    telemetry.record_accepted(BlobOrigin::Demand);
    telemetry.record_accepted(BlobOrigin::Demand);
    telemetry.record_refused(BlobOrigin::Demand, E_INVALIDARG);
    telemetry.record_refused(BlobOrigin::Demand, D3D12_ERROR_ADAPTER_NOT_FOUND);
    telemetry.record_refused(BlobOrigin::Demand, D3D12_ERROR_ADAPTER_NOT_FOUND);
    telemetry.record_refused(BlobOrigin::Demand, D3D12_ERROR_DRIVER_VERSION_MISMATCH);
    telemetry.record_refused(BlobOrigin::Demand, D3D12_ERROR_DRIVER_VERSION_MISMATCH);
    telemetry.record_refused(BlobOrigin::Demand, D3D12_ERROR_DRIVER_VERSION_MISMATCH);
    telemetry.record_refused(BlobOrigin::Demand, E_OUTOFMEMORY);
    telemetry.record_refused(BlobOrigin::Demand, E_FAIL);
    for _ in 0..4 {
        telemetry.record_cold_miss(BlobOrigin::Demand);
    }

    // Prefetch outcomes
    for _ in 0..5 {
        telemetry.record_accepted(BlobOrigin::Prefetch);
    }
    telemetry.record_refused(BlobOrigin::Prefetch, E_INVALIDARG);
    telemetry.record_refused(BlobOrigin::Prefetch, D3D12_ERROR_DRIVER_VERSION_MISMATCH);
    telemetry.record_cold_miss(BlobOrigin::Prefetch);
    telemetry.record_cold_miss(BlobOrigin::Prefetch);

    let snap = telemetry.snapshot();
    assert_eq!(
        snap.demand,
        BlobOutcomeSnapshot {
            accepted: 2,
            refused_invalid_arg: 1,
            refused_adapter_not_found: 2,
            refused_driver_version_mismatch: 3,
            refused_other: 2,
            miss_cold: 4,
        }
    );
    assert_eq!(
        snap.prefetch,
        BlobOutcomeSnapshot {
            accepted: 5,
            refused_invalid_arg: 1,
            refused_adapter_not_found: 0,
            refused_driver_version_mismatch: 1,
            refused_other: 0,
            miss_cold: 2,
        }
    );
    assert_eq!(snap.demand.refused_total(), 8);
    assert_eq!(snap.prefetch.refused_total(), 2);
    assert_eq!(snap.total_events(), 23);

    let summary = snap.format_summary().expect("non-zero telemetry emits summary");
    assert_eq!(
        summary,
        "driver-blob outcomes: accepted=7 (demand=2, prefetch=5), refused=10 [E_INVALIDARG=2, ADAPTER_NOT_FOUND=2, DRIVER_VERSION_MISMATCH=4, other=2] (demand=8, prefetch=2), cold_miss=6 (demand=4, prefetch=2)"
    );
}

#[test]
fn driver_blob_refusal_log_formats_scope_hr_origin_and_rate_limits() {
    use crate::util::E_INVALIDARG;

    assert!(!should_log_refusal(0));
    for n in 1..=16 {
        assert!(should_log_refusal(n), "first 16 refusals must log: {n}");
    }
    assert!(!should_log_refusal(17));
    assert!(!should_log_refusal(31));
    assert!(should_log_refusal(32));
    assert!(!should_log_refusal(33));
    assert!(should_log_refusal(64));

    let agility = DriverCacheScope::WindowsD3d12 { adapter_driver: 0x10de_0001, agility_sdk: Some(614) };
    let inbox = DriverCacheScope::WindowsD3d12 { adapter_driver: 0x10de_0001, agility_sdk: None };
    let wine = DriverCacheScope::WineVkd3d { adapter_driver: 0x10de_0001, runtime_id: 0x1234 };

    let line_agility = format_blob_refusal_line(
        1,
        "graphics-stream-db",
        0x0123_4567_89ab_cdef,
        E_INVALIDARG,
        agility,
        BlobOrigin::Demand,
    );
    assert!(line_agility.contains("driver-blob refused #1 (graphics-stream-db, key=0123456789abcdef, hr=0x80070057 [E_INVALIDARG]"));
    assert!(line_agility.contains(&format!("scope=win-d3d12(agility=614,digest={:016x})", agility.digest().unwrap())));
    assert!(line_agility.ends_with(", origin=demand)"));

    let line_inbox = format_blob_refusal_line(
        32,
        "compute",
        0xdead_beef,
        D3D12_ERROR_DRIVER_VERSION_MISMATCH,
        inbox,
        BlobOrigin::Prefetch,
    );
    assert!(line_inbox.contains("driver-blob refused #32 (compute, key=00000000deadbeef, hr=0x887e0002 [D3D12_ERROR_DRIVER_VERSION_MISMATCH]"));
    assert!(line_inbox.contains(&format!("scope=win-d3d12(inbox,digest={:016x})", inbox.digest().unwrap())));
    assert!(line_inbox.ends_with(", origin=prefetch)"));

    let line_wine = format_blob_refusal_line(
        2,
        "two-pass-mesh",
        0x42,
        D3D12_ERROR_ADAPTER_NOT_FOUND,
        wine,
        BlobOrigin::Demand,
    );
    assert!(line_wine.contains("hr=0x887e0001 [D3D12_ERROR_ADAPTER_NOT_FOUND]"));
    assert!(line_wine.contains(&format!("scope=wine-vkd3d(digest={:016x})", wine.digest().unwrap())));
    assert_eq!(DriverCacheScope::Unknown.describe(), "unknown");
}

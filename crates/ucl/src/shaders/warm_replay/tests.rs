#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn graphics_scope_keeps_the_native_key_without_direct_mesh() {
    for native in [0, 7, u64::MAX] {
        assert_eq!(graphics_scope(native, false, false), native);
        assert_eq!(graphics_scope(native, false, true), native);
    }
}

#[test]
fn graphics_scope_isolates_both_link_modes_from_unversioned_receipts() {
    let native = 7;
    let plain = graphics_scope(native, true, false);
    let compact = graphics_scope(native, true, true);
    assert_ne!(plain, native);
    assert_ne!(compact, native);
    assert_ne!(plain, compact);
    for link in [false, true] {
        assert_ne!(graphics_scope(native, true, link), graphics_scope(native + 1, true, link));
    }
}

#[test]
fn graphics_scope_prevents_cross_mode_deferral_of_a_two_pass_recipe() {
    let dir = std::env::temp_dir().join(format!("ucl-graphics-scope-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let graphics = dir.join("tp-ms-test.pso");
    let compute = dir.join("tp-cs-test.pso");
    std::fs::write(&graphics, b"graphics").unwrap();
    std::fs::write(&compute, b"compute").unwrap();
    let known = driver_files(&dir).unwrap();
    let open = |key| Index::open(&dir, &known, key, 4).unwrap();
    let store = |key, recipe| {
        let (_, files) = capture(|| {
            accepted(Some(&graphics), b"graphics");
            accepted(Some(&compute), b"compute");
            true
        });
        let book = open(key);
        book.add(recipe, files, true);
        book.save();
    };
    let native = 7;
    let plain = graphics_scope(native, true, false);
    let compact = graphics_scope(native, true, true);
    store(native, 1);
    store(plain, 2);
    store(compact, 3);
    for (scope, expected) in [(native, 1), (plain, 2), (compact, 3)] {
        let book = open(scope);
        for recipe in 1..=3 {
            assert_eq!(book.can_defer(recipe), recipe == expected);
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn verified_mesh_direct_receipt_needs_exact_route_and_one_valid_graphics_file() {
    let dir = std::env::temp_dir().join(format!("ucl-warm-direct-route-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let gfx = dir.join("gfx-direct.pso");
    let cs = dir.join("tp-cs-fallback.pso");
    std::fs::write(&gfx, b"gfx").unwrap();
    std::fs::write(&cs, b"compute").unwrap();
    let open = || Index::open(&dir, &driver_files(&dir).unwrap(), 1, 4).unwrap();
    let replay = |direct: bool, graphics: Option<&[u8]>, compute: Option<&[u8]>| capture(|| {
        if let Some(bytes) = graphics { accepted(Some(&gfx), bytes); }
        if let Some(bytes) = compute { accepted(Some(&cs), bytes); }
        if direct { direct_mesh_replayed(); }
        true
    }).1;
    let book = open();
    let direct = replay(true, Some(b"gfx"), None);
    book.add(1, direct.clone(), true);
    // A previous direct replay must not leak its marker to a fallback on the same thread.
    book.add(2, replay(false, Some(b"gfx"), None), true);
    book.add(3, replay(false, Some(b"gfx"), Some(b"wrong!!")), true);
    book.add(4, replay(false, Some(b"gfx"), Some(b"compute")), true);
    book.add(5, replay(true, Some(b"bad"), None), true);
    book.add(6, replay(true, None, Some(b"compute")), true);
    book.add(7, replay(true, Some(b"gfx"), Some(b"compute")), true);
    book.add(8, direct, false);
    book.save();
    let saved = open();
    for key in 1..=8 {
        assert_eq!(saved.can_defer(key), matches!(key, 1 | 4), "recipe {key}");
    }
    std::fs::remove_file(&cs).unwrap();
    let without_cs = open();
    assert!(without_cs.can_defer(1));
    assert!(!without_cs.can_defer(4));
    std::fs::remove_file(&gfx).unwrap();
    assert!(!open().can_defer(1));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn verified_mesh_needs_both_unchanged_driver_files() {
    let dir = std::env::temp_dir().join(format!("ucl-warm-mesh-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let graphics = dir.join("tp-ms-test.pso");
    let compute = dir.join("tp-cs-test.pso");
    std::fs::write(&graphics, b"graphics").unwrap();
    std::fs::write(&compute, b"compute").unwrap();
    let open = || Index::open(&dir, &driver_files(&dir).unwrap(), 1, 4).unwrap();
    let capture_passes = |compute_bytes: &[u8]| capture(|| {
        accepted(Some(&graphics), b"graphics");
        accepted(Some(&compute), compute_bytes);
        true
    }).1;
    let book = open();
    book.add(1, capture_passes(b"wrong"), true);
    book.add(2, capture_passes(b"compute"), true);
    book.save();
    assert!(!open().can_defer(1));
    assert!(open().can_defer(2));
    std::fs::remove_file(&compute).unwrap();
    assert!(!open().can_defer(2));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn verified_mesh_accepts_driver_cache_gfx_and_compute_names() {
    let dir = std::env::temp_dir().join(format!("ucl-warm-mesh-real-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let graphics = dir.join("gfx-9b08d56cb6957a44-7984.pso");
    let compute = dir.join("56be0fb0629df03a-440f8-0-0b5a42b25d50e0ab-1.pso");
    std::fs::write(&graphics, b"graphics").unwrap();
    std::fs::write(&compute, b"compute").unwrap();
    let open = || Index::open(&dir, &driver_files(&dir).unwrap(), 1, 4).unwrap();
    let (_, files) = capture(|| {
        accepted(Some(&graphics), b"graphics");
        accepted(Some(&compute), b"compute");
        true
    });
    let book = open();
    book.add(7, files, true);
    book.save();
    assert!(open().can_defer(7));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn concurrent_workers_merge_checkpoints_across_chunk_and_worker_changes() {
    let dir = std::env::temp_dir().join(format!("ucl-warm-replay-merge-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let blob_a = dir.join("gfx-chunk-a.pso");
    let blob_b = dir.join("gfx-chunk-b.pso");
    let blob_c = dir.join("gfx-chunk-c.pso");
    std::fs::write(&blob_a, b"blob-a").unwrap();
    std::fs::write(&blob_b, b"blob-b").unwrap();
    std::fs::write(&blob_c, b"blob-c").unwrap();
    let capture_one = |path: &Path, bytes: &[u8]| {
        capture(|| {
            accepted(Some(path), bytes);
            true
        })
        .1
    };
    let files_a = capture_one(&blob_a, b"blob-a");
    let files_b = capture_one(&blob_b, b"blob-b");
    let files_c = capture_one(&blob_c, b"blob-c");
    let open = |key: u64, windows: u32| Index::open(&dir, &driver_files(&dir).unwrap(), key, windows).unwrap();

    // Opening both workers before either writes exercises stale snapshots + locked merge.
    let worker_a = open(99, 4);
    let worker_b = open(99, 4);
    std::thread::scope(|scope| {
        let fa = files_a.clone();
        scope.spawn(move || {
            for id in 0..35u64 {
                worker_a.add(id, fa.clone(), false);
            }
            worker_a.save();
        });
        let fb = files_b.clone();
        scope.spawn(move || {
            for id in 35..70u64 {
                worker_b.add(id, fb.clone(), false);
            }
            worker_b.save();
        });
    });

    let reopened = open(99, 4);
    for id in 0..70u64 {
        assert!(reopened.can_defer(id), "merged recipe {id} must persist across worker/chunk counts");
    }
    assert!(!open(100, 4).can_defer(0), "distinct native key stays isolated");
    assert!(!open(99, 8).can_defer(0), "distinct window mask stays isolated");

    // An interrupted worker that crosses a checkpoint batch persists without calling `save()`.
    for id in 70..(70 + CHECKPOINT_BATCH as u64) {
        reopened.add(id, files_c.clone(), false);
    }
    drop(reopened);
    let after_interrupt = open(99, 4);
    for id in 0..(70 + CHECKPOINT_BATCH as u64) {
        assert!(after_interrupt.can_defer(id), "checkpointed recipe {id} must survive interrupt");
    }

    // Removing one blob invalidates only recipes referencing that blob.
    std::fs::remove_file(&blob_a).unwrap();
    let after_delete = open(99, 4);
    assert!(!after_delete.can_defer(0));
    assert!(after_delete.can_defer(35));
    assert!(after_delete.can_defer(70));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn transient_read_error_does_not_wipe_existing_index_or_drop_pending() {
    use std::os::windows::fs::OpenOptionsExt;

    let dir = std::env::temp_dir().join(format!("ucl-warm-replay-transient-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let blob_a = dir.join("gfx-keep-a.pso");
    let blob_b = dir.join("gfx-keep-b.pso");
    let blob_c = dir.join("gfx-keep-c.pso");
    std::fs::write(&blob_a, b"keep-a").unwrap();
    std::fs::write(&blob_b, b"keep-b").unwrap();
    std::fs::write(&blob_c, b"keep-c").unwrap();
    let capture_one = |path: &Path, bytes: &[u8]| {
        capture(|| {
            accepted(Some(path), bytes);
            true
        })
        .1
    };
    let files_a = capture_one(&blob_a, b"keep-a");
    let files_b = capture_one(&blob_b, b"keep-b");
    let files_c = capture_one(&blob_c, b"keep-c");
    let open = || Index::open(&dir, &driver_files(&dir).unwrap(), 77, 4).unwrap();

    // Seed an existing verified receipt on disk with recipe 1.
    let seed = open();
    seed.add(1, files_a.clone(), false);
    seed.save();
    let before = std::fs::read(&seed.path).unwrap();

    // Reopen a worker, then hold an exclusive non-shared handle to the receipt file to force
    // a transient Win32 sharing violation during merge_and_save.
    let writer = open();
    let hold = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(0)
        .open(&writer.path)
        .unwrap();
    writer.add(2, files_b.clone(), false);
    writer.save();
    assert_eq!(
        writer.state.lock().unwrap().pending.len(),
        1,
        "transient read error must retain unsaved pending entries for retry"
    );
    drop(hold);

    // Existing on-disk receipt must be untouched byte-for-byte.
    assert_eq!(std::fs::read(&writer.path).unwrap(), before);
    assert!(open().can_defer(1));

    // Once the transient lock clears, retrying save merges and persists both recipes.
    writer.save();
    assert!(writer.state.lock().unwrap().pending.is_empty());
    let merged = open();
    assert!(merged.can_defer(1));
    assert!(merged.can_defer(2));

    // Even if the on-disk file is later removed, saving a new entry unions state.entries so
    // already-known validated recipes are preserved.
    std::fs::remove_file(&merged.path).unwrap();
    merged.add(3, files_c, false);
    merged.save();
    let restored = open();
    assert!(restored.can_defer(1));
    assert!(restored.can_defer(2));
    assert!(restored.can_defer(3));
    std::fs::remove_dir_all(dir).unwrap();
}

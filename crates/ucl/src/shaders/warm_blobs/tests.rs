#![cfg(feature = "t-core-host")]
use super::*;
#[test]
fn warm_receipt_matches_only_the_validated_blob_and_layout() {
    let dir = std::env::temp_dir().join(format!("ucl-warm-receipt-{}", std::process::id()));
    let book = Verified::open(&dir, 1);
    let path = book.path.clone();
    let file = Path::new("123.chain.pso");
    let key = stamp(file, 1, &[3, 4]);
    book.record(key);
    book.save();
    let book = Verified::open(&dir, 1);
    assert!(book.contains(&key));
    assert!(!book.contains(&stamp(file, 2, &[3, 4])));
    assert!(!book.contains(&stamp(file, 1, &[3, 5])));
    assert!(!book.contains(&stamp(Path::new("123.pso"), 1, &[3, 4])));
    let mut contents = std::fs::read(&path).unwrap();
    contents[8] ^= 1;
    std::fs::write(&path, contents).unwrap();
    assert!(!Verified::open(&dir, 1).contains(&key));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn workers_reuse_previous_slices_and_merge_concurrent_checkpoints() {
    let dir = std::env::temp_dir().join(format!("ucl-warm-workers-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let native = 41;
    let first = [1, 2, 3];
    let body: Vec<_> = first.iter().flat_map(|v: &u64| v.to_le_bytes()).collect();
    let legacy = [digest(&body.as_slice()).to_le_bytes().as_slice(), &body].concat();
    std::fs::write(legacy_path(&dir, native, "27/28"), legacy).unwrap();
    let a = Verified::open(&dir, native);
    let b = Verified::open(&dir, native);
    assert!(a.contains(&first));
    std::thread::scope(|scope| {
        for (worker, group) in [(a, 2), (b, 3)] {
            scope.spawn(move || {
                // Opening both workers before either writes exercises stale snapshots.
                for i in 0..64 { worker.record([group, i, 0]); }
                worker.save();
            });
        }
    });
    let merged = Verified::open(&dir, native);
    assert!(merged.contains(&first));
    for i in 0..64 {
        assert!(merged.contains(&[2, i, 0]) && merged.contains(&[3, i, 0]));
    }
    let other_device = Verified::open(&dir, native + 1);
    assert!(!other_device.contains(&first) && !other_device.contains(&[2, 0, 0]));
    // An interrupted worker leaves its last complete checkpoint for a later launch.
    for i in 0..64 { merged.record([4, i, 0]); }
    drop(merged);
    assert!(Verified::open(&dir, native).contains(&[4, 63, 0]));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_failed_checkpoint_is_tried_again_after_64_more_entries() {
    let dir = std::env::temp_dir().join(format!("ucl-warm-failed-{}", std::process::id()));
    let book = Verified::open(&dir, 7);
    std::fs::create_dir_all(&book.path).unwrap();
    for i in 0..100 { book.record([5, i, 0]); }
    assert_eq!(book.keys.lock().unwrap().failed_at, 64);
    std::fs::remove_dir(&book.path).unwrap();
    for i in 100..128 { book.record([5, i, 0]); }
    let reopened = Verified::open(&dir, 7);
    assert!(reopened.contains(&[5, 0, 0]) && reopened.contains(&[5, 127, 0]));
    std::fs::remove_dir_all(dir).unwrap();
}

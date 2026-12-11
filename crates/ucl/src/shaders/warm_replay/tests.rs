use super::*;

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

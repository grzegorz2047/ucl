#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn discovery_distinguishes_absent_incomplete_and_ready_compute_corpora() {
    let root = std::env::temp_dir().join(format!("ucl-corpus-discovery-{}", std::process::id()));
    let dir = root.join(".ucl/pso-corpus");
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }
    let _cleanup = Cleanup(root.clone());
    assert!(discover(&root).unwrap().is_none());
    std::fs::create_dir_all(dir.join("compute")).unwrap();
    assert!(discover(&root).is_err());
    std::fs::write(dir.join("complete"), "0 1\n").unwrap();
    std::fs::write(dir.join("windows"), "1\n").unwrap();
    assert!(discover(&root).is_err());
    std::fs::write(dir.join("compute/0000000000000010.dxbc"), []).unwrap();
    let corpus = discover(&root).unwrap().unwrap();
    assert_eq!(corpus.compute[0].0, 16);
    assert_eq!(corpus.compute_path(16), Some(dir.join("compute/0000000000000010.dxbc").as_path()));
    assert!(corpus.compute_path(17).is_none());
    assert!(corpus.graphics_path().is_none());
    assert_eq!(corpus.windows, 1);
    assert_eq!(corpus.identity(), None);
    std::fs::write(dir.join("identity"), "00".repeat(32)).unwrap();
    assert_eq!(discover(&root).unwrap().unwrap().identity(), Some([0; 32]));
    std::fs::write(dir.join("identity"), "truncated").unwrap();
    assert!(discover(&root).is_err());
    std::fs::remove_file(dir.join("identity")).unwrap();
    std::fs::write(dir.join("windows"), "255").unwrap();
    assert!(discover(&root).is_err());
    std::fs::write(dir.join("windows"), "0").unwrap();
    assert!(discover(&root).is_err());
}

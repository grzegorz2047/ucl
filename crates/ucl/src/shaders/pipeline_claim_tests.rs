#![cfg(feature = "t-core-host")]
use super::{claim_path_for, Claim, ClaimAcquire};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

struct TempDir(PathBuf);
impl TempDir {
    fn new(prefix: &str) -> Self {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct ChildGuard(std::process::Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn claim_child_role_entrypoint() {
    if std::env::var("UCL_CLAIM_TEST_ROLE").as_deref() != Ok("hold") {
        return;
    }
    let blob = PathBuf::from(std::env::var("UCL_CLAIM_TEST_BLOB").expect("blob path"));
    let _claim = match Claim::acquire(&blob) {
        ClaimAcquire::Acquired(claim) => claim,
        ClaimAcquire::HeldElsewhere => panic!("unexpected contention in child"),
        ClaimAcquire::Unavailable(e) => panic!("claim unavailable in child: {e}"),
    };
    println!("LOCKED");
    std::io::stdout().flush().unwrap();
    std::thread::sleep(Duration::from_secs(60));
}

#[test]
fn claims_are_exclusive_adopt_orphans_and_report_filesystem_errors() {
    let dir = TempDir::new("ucl-claim");
    let blob = dir.0.join("nested").join("one.pso");
    let first = match Claim::acquire(&blob) {
        ClaimAcquire::Acquired(claim) => claim,
        _ => panic!("first claim must succeed"),
    };
    assert!(claim_path_for(&blob).is_file());
    assert!(matches!(Claim::acquire(&blob), ClaimAcquire::HeldElsewhere));
    assert!(matches!(Claim::acquire(&dir.0.join("two.pso")), ClaimAcquire::Acquired(_)));
    drop(first);
    assert!(!claim_path_for(&blob).exists());

    std::fs::write(claim_path_for(&blob), b"orphan from old protocol").unwrap();
    let adopted = match Claim::acquire(&blob) {
        ClaimAcquire::Acquired(claim) => claim,
        _ => panic!("unlocked orphan must be adopted"),
    };
    drop(adopted);
    assert!(!claim_path_for(&blob).exists());

    let file = dir.0.join("not-a-directory");
    std::fs::write(&file, b"x").unwrap();
    assert!(matches!(Claim::acquire(&file.join("bad.pso")), ClaimAcquire::Unavailable(_)));
}

#[test]
fn forced_process_termination_releases_a_claim_immediately() {
    let dir = TempDir::new("ucl-claim-kill");
    let blob = dir.0.join("driver").join("killed.pso");
    let mut child = ChildGuard(std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "shaders::pipeline_claim_tests::claim_child_role_entrypoint", "--nocapture"])
        .env("UCL_CLAIM_TEST_ROLE", "hold")
        .env("UCL_CLAIM_TEST_BLOB", &blob)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap());
    let mut lines = BufReader::new(child.0.stdout.take().unwrap()).lines();
    let ready = lines.by_ref().any(|line| line.is_ok_and(|line| line.trim() == "LOCKED"));
    assert!(ready, "child did not acquire claim");
    assert!(matches!(Claim::acquire(&blob), ClaimAcquire::HeldElsewhere));

    child.0.kill().unwrap();
    let _ = child.0.wait();
    assert!(!claim_path_for(&blob).exists());
    let recovered = match Claim::acquire(&blob) {
        ClaimAcquire::Acquired(claim) => claim,
        _ => panic!("terminated owner's claim must be free"),
    };
    drop(recovered);
    assert!(!claim_path_for(&blob).exists());
}

//! `ucl run` on an original Xbox title, with `tests/testcore` in place of the emulator core.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Removed with everything in it at the end of a test.
struct TempDir(PathBuf);

impl TempDir {
    /// With `games/default.xbe`: a header with the title ID 5443_0001 and the name "Core Test".
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("ucl-cores-{name}-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("games")).unwrap();
        std::fs::create_dir_all(dir.join("cores")).unwrap();
        let mut xbe = vec![0u8; 0x230];
        let mut put = |at: usize, v: u32| xbe[at..at + 4].copy_from_slice(&v.to_le_bytes());
        put(0x104, 0x1_0000); // base
        put(0x108, 0x230); // size of the headers
        put(0x118, 0x1_0180); // certificate
        put(0x188, 0x5443_0001);
        xbe[..4].copy_from_slice(b"XBEH");
        for (i, c) in "Core Test".bytes().enumerate() {
            xbe[0x18C + 2 * i] = c;
        }
        std::fs::write(dir.join("games/default.xbe"), xbe).unwrap();
        Self(dir)
    }

    fn with_core(name: &str) -> Self {
        let dir = Self::new(name);
        let dll = Path::new(env!("CARGO_BIN_EXE_ucl")).with_file_name("ucl_testcore.dll");
        assert!(dll.exists(), "{} missing: run `cargo build --workspace` first", dll.display());
        std::fs::copy(dll, dir.0.join("cores/ucl_xbox.dll")).unwrap();
        dir
    }

    fn run(&self, args: &[&str], core_does: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_ucl"))
            .arg("run")
            .args(args)
            .arg(self.0.join("games"))
            .env("UCL_DATA_ROOT", self.0.join("user"))
            .env("UCL_CORES_DIR", self.0.join("cores"))
            .env("UCL_TESTCORE", core_does)
            .output()
            .unwrap()
    }

    fn log(&self) -> String {
        std::fs::read_to_string(self.0.join("user/XBOX-54430001/logs/ucl.log")).unwrap_or_default()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_core_runs_the_title_until_its_window_closes() {
    for (name, args) in [("child", &[][..]), ("in-process", &["--in-process"][..])] {
        let dir = TempDir::with_core(name);
        let output = dir.run(args, "");
        let (out, log) = (String::from_utf8_lossy(&output.stdout).into_owned(), dir.log());
        assert_eq!(output.status.code(), Some(0), "{name}: {output:?}\n{log}");
        assert!(out.contains("starting 'Core Test'"), "{out}");
        assert!(log.contains("testcore 1 runs XBOX-54430001"), "{log}");
        assert!(log.contains("core: title 54430001 at "), "{log}");
        assert!(log.contains("ended with 0 after 3 frames"), "{log}");
        assert_eq!(std::fs::read(dir.0.join("user/XBOX-54430001/pls/save.txt")).unwrap(), b"saved");
    }
}

#[test]
fn the_exit_code_of_the_core_is_that_of_ucl() {
    let output = TempDir::with_core("fail").run(&[], "fail");
    assert_eq!(output.status.code(), Some(11), "{output:?}");
}

#[test]
fn a_title_that_restarts_gets_a_new_process() {
    let dir = TempDir::with_core("again");
    let output = dir.run(&[], "again");
    let out = String::from_utf8_lossy(&output.stdout).into_owned();
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert_eq!(out.matches("The title restarts.").count(), 1, "{out}");
    assert!(dir.log().contains("ended with 0 after 3 frames"), "{}", dir.log());
}

#[test]
fn a_missing_or_wrong_core_is_named() {
    let dir = TempDir::new("missing");
    let output = dir.run(&[], "");
    let err = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_eq!(output.status.code(), Some(2), "{err}");
    assert!(err.contains("original Xbox") && err.contains("ucl_xbox.dll is missing"), "{err}");

    let output = TempDir::with_core("old").run(&[], "old");
    let err = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_eq!(output.status.code(), Some(2), "{err}");
    assert!(err.contains("another version of UCL"), "{err}");
}

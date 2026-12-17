#![cfg(feature = "t-core-host")]
use super::*;
use std::io::{BufRead, BufReader, Write};
use std::time::{Duration, Instant};

struct ChildGuard(std::process::Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn test_kill_on_close_job_terminates_child_on_drop() {
    const CHILD_ENV: &str = "UCL_TEST_KILL_ON_CLOSE_CHILD";
    const SURVIVED_EXIT_CODE: i32 = 42;

    if std::env::var_os(CHILD_ENV).is_some() {
        println!("READY");
        let _ = std::io::stdout().flush();
        std::thread::sleep(Duration::from_secs(30));
        println!("SURVIVED");
        let _ = std::io::stdout().flush();
        std::process::exit(SURVIVED_EXIT_CODE);
    }

    let job = KillOnCloseJob::new().expect("KillOnCloseJob::new must succeed on Windows");
    assert!(!job.assign_handle(std::ptr::null_mut()));

    let mut child = ChildGuard(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "child_job::tests::test_kill_on_close_job_terminates_child_on_drop",
                "--nocapture",
            ])
            .env(CHILD_ENV, "1")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn child test process"),
    );

    assert!(
        job.assign_child(&child.0),
        "AssignProcessToJobObject must succeed for child process"
    );

    let stdout = child.0.stdout.take().expect("stdout piped");
    let mut lines = BufReader::new(stdout).lines();
    let ready = lines
        .by_ref()
        .any(|line| line.is_ok_and(|l| l.trim() == "READY"));
    assert!(ready, "child process did not signal READY before job drop");
    assert!(
        child.0.try_wait().expect("try_wait").is_none(),
        "child process must still be alive before KillOnCloseJob is dropped"
    );

    let started = Instant::now();
    drop(job);
    let status = child.0.wait().expect("wait for terminated child");
    let elapsed = started.elapsed();

    // Note: Windows NT terminates processes on `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` (`CloseHandle`)
    // with exit code 0 (`STATUS_SUCCESS`), so verify termination by prompt exit (< 3 s) and
    // absence of the post-sleep sentinel (`SURVIVED` / exit code 42) rather than `!status.success()`.
    let survived = lines
        .by_ref()
        .any(|line| line.is_ok_and(|l| l.trim() == "SURVIVED"));
    assert!(
        !survived && status.code() != Some(SURVIVED_EXIT_CODE),
        "child must be terminated by JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE rather than completing its sleep (status={status:?})"
    );
    assert!(
        elapsed < Duration::from_secs(3),
        "child must terminate promptly on job close, took {elapsed:?} (status={status:?})"
    );
}

#![cfg(feature = "t-d3d12x-misc")]
use super::*;
use std::sync::mpsc;

struct Blocking {
    first: bool,
    entered: mpsc::Sender<()>,
    release: mpsc::Receiver<()>,
    output: Arc<Mutex<Vec<u8>>>,
}

impl Sink for Blocking {
    fn append(&mut self, bytes: &[u8]) -> bool {
        if self.first {
            self.first = false;
            self.entered.send(()).unwrap();
            self.release.recv().unwrap();
        }
        self.output.lock().unwrap().extend_from_slice(bytes);
        true
    }
}

#[test]
fn flush_waits_for_the_shared_in_flight_batch_and_later_producers() {
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let output = Arc::new(Mutex::new(Vec::new()));
    let journal = Arc::new(Journal::with_sink(
        HashSet::new(),
        Box::new(Blocking { first: true, entered: entered_tx, release: release_rx, output: output.clone() }),
        Duration::ZERO,
        None,
    ));
    journal.note(1);
    entered_rx.recv_timeout(Duration::from_secs(2)).expect("writer did not take the first batch");
    journal.note(2);
    let waiter = journal.clone();
    let (flushed_tx, flushed_rx) = mpsc::channel();
    std::thread::spawn(move || flushed_tx.send(waiter.flush_bounded(Duration::from_secs(2))).unwrap());
    assert!(matches!(flushed_rx.recv_timeout(Duration::from_millis(20)), Err(mpsc::RecvTimeoutError::Timeout)));
    release_tx.send(()).unwrap();
    assert!(flushed_rx.recv_timeout(Duration::from_secs(2)).unwrap());
    assert_eq!(String::from_utf8(output.lock().unwrap().clone()).unwrap(), "0000000000000001\n0000000000000002\n");
    assert!(journal.shutdown_bounded(Duration::from_secs(2)));
}

struct FailOnce {
    failed: bool,
    output: Arc<Mutex<Vec<u8>>>,
}

impl Sink for FailOnce {
    fn append(&mut self, bytes: &[u8]) -> bool {
        if !self.failed {
            self.failed = true;
            self.output.lock().unwrap().extend_from_slice(&bytes[..8.min(bytes.len())]);
            return false;
        }
        self.output.lock().unwrap().extend_from_slice(bytes);
        true
    }
}

#[test]
fn failed_batch_is_retried_before_later_keys() {
    let output = Arc::new(Mutex::new(Vec::new()));
    let journal = Journal::with_sink(
        HashSet::new(),
        Box::new(FailOnce { failed: false, output: output.clone() }),
        Duration::from_millis(1),
        None,
    );
    journal.note(0xdead_beef_0000_0003);
    journal.note(0xdead_beef_0000_0004);
    assert!(journal.flush_bounded(Duration::from_secs(2)));
    journal.note(0xdead_beef_0000_0005);
    assert!(journal.flush_bounded(Duration::from_secs(2)));
    let text = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    let keys: Vec<u64> = text.lines().filter_map(|line| u64::from_str_radix(line, 16).ok()).filter(|&key| key != 0).collect();
    assert_eq!(keys, [0xdead_beef_0000_0003, 0xdead_beef_0000_0004, 0xdead_beef_0000_0005]);
    assert!(journal.shutdown_bounded(Duration::from_secs(2)));
}

#[test]
fn shutdown_is_bounded_when_the_only_writer_is_blocked() {
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let journal = Journal::with_sink(
        HashSet::new(),
        Box::new(Blocking { first: true, entered: entered_tx, release: release_rx, output: Arc::new(Mutex::new(Vec::new())) }),
        Duration::ZERO,
        None,
    );
    journal.note(6);
    entered_rx.recv_timeout(Duration::from_secs(2)).expect("writer did not block");
    let start = Instant::now();
    assert!(!journal.shutdown_bounded(Duration::from_millis(20)));
    assert!(start.elapsed() < Duration::from_millis(500), "bounded shutdown waited {:?}", start.elapsed());
    release_tx.send(()).unwrap();
    assert!(journal.shutdown_bounded(Duration::from_secs(2)));
}

#[test]
fn worker_start_failure_defers_ordered_unique_writes_until_shutdown() {
    let path = std::env::temp_dir().join(format!("ucl-used-no-worker-{}.txt", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let journal = Journal::stopped_file(path.clone(), [7].into());
    journal.note(8);
    journal.note(7);
    journal.note(9);
    journal.note(8);
    assert!(!path.exists(), "the producer performed file I/O");
    assert!(journal.shutdown_bounded(Duration::from_secs(2)));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "0000000000000008\n0000000000000009\n");
    let _ = std::fs::remove_file(path);
}

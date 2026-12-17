#![cfg(feature = "t-core-host")]
use super::RunningPermit;
use std::sync::{mpsc, Condvar, Mutex};
use std::time::Duration;

#[test]
fn unwind_releases_the_slot_and_wakes_a_waiter() {
    let state = (Mutex::new(0usize), Condvar::new());
    let (started_tx, started_rx) = mpsc::channel();
    let (acquired_tx, acquired_rx) = mpsc::channel();
    std::thread::scope(|scope| {
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _permit = RunningPermit::enter(&state, 1);
            scope.spawn(|| {
                started_tx.send(()).unwrap();
                let _waiting = RunningPermit::enter(&state, 1);
                acquired_tx.send(()).unwrap();
            });
            started_rx.recv().unwrap();
            panic!("simulated driver panic");
        }));
        assert!(panicked.is_err());
        acquired_rx.recv_timeout(Duration::from_secs(1)).expect("waiter stayed blocked after unwind");
    });
    assert_eq!(*state.0.lock().unwrap_or_else(|e| e.into_inner()), 0);
}

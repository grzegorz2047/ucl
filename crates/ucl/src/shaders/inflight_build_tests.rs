#![cfg(feature = "t-core-host")]
use super::{InflightBuilds, InflightGuard, PipelineCacheIdentity, PipelineRoot};
use std::path::PathBuf;
use std::sync::{mpsc, Condvar, Mutex};
use std::time::Duration;

fn identity(dxil: &[u8], flags: i32, node: u32, root: PipelineRoot, samplers: &[u32], path: &str) -> PipelineCacheIdentity {
    PipelineCacheIdentity::new(dxil, flags, node, root, samplers.to_vec(), Some(PathBuf::from(path)))
}

#[test]
fn identity_covers_every_pipeline_input() {
    let base = identity(b"abc", 0, 0, PipelineRoot::Whole, &[1, 2], "a.pso");
    assert_eq!(base, identity(b"abc", 0, 0, PipelineRoot::Whole, &[1, 2], "a.pso"));
    assert_ne!(base, identity(b"abd", 0, 0, PipelineRoot::Whole, &[1, 2], "a.pso"));
    assert_ne!(base, identity(b"abc", 1, 0, PipelineRoot::Whole, &[1, 2], "a.pso"));
    assert_ne!(base, identity(b"abc", 0, 2, PipelineRoot::Whole, &[1, 2], "a.pso"));
    assert_ne!(base, identity(b"abc", 0, 0, PipelineRoot::DirectChain, &[1, 2], "a.pso"));
    assert_ne!(base, identity(b"abc", 0, 0, PipelineRoot::IndirectChain, &[1, 2], "a.pso"));
    assert_ne!(base, identity(b"abc", 0, 0, PipelineRoot::Whole, &[1, 3], "a.pso"));
    assert_ne!(base, identity(b"abc", 0, 0, PipelineRoot::Whole, &[1, 2], "b.pso"));
    assert_ne!(base, PipelineCacheIdentity::new(b"abc", 0, 0, PipelineRoot::Whole, vec![1, 2], None));
}

#[test]
fn indirect_selection_adds_indirect_pieces_without_changing_direct_pieces() {
    assert_eq!(super::split_piece_roots(false), &[PipelineRoot::DirectChain]);
    assert_eq!(super::split_piece_roots(true), &[PipelineRoot::DirectChain, PipelineRoot::IndirectChain]);
    assert!(super::split_whole_roots(false).is_empty());
    assert_eq!(
        super::split_whole_roots(true),
        &[PipelineRoot::DirectChain, PipelineRoot::IndirectChain],
    );
}

#[test]
fn required_indirect_piece_preparation_is_capped_at_two_workers() {
    assert_eq!(super::required_piece_workers(0, PipelineRoot::IndirectChain), 0);
    assert_eq!(super::required_piece_workers(1, PipelineRoot::IndirectChain), 1);
    assert_eq!(super::required_piece_workers(2, PipelineRoot::IndirectChain), 2);
    assert_eq!(super::required_piece_workers(25, PipelineRoot::IndirectChain), 2);
    assert_eq!(super::required_piece_workers(25, PipelineRoot::DirectChain), 1);
}

#[test]
fn same_build_waits_while_distinct_builds_and_failures_can_proceed() {
    let state = (Mutex::new(InflightBuilds::default()), Condvar::new());
    let base = identity(b"program", 0, 0, PipelineRoot::Whole, &[], "same.pso");
    let other = identity(b"other", 0, 0, PipelineRoot::Whole, &[], "other.pso");
    let first = InflightGuard::enter(&state, base.clone());
    drop(InflightGuard::enter(&state, other));

    let (started_tx, started_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            started_tx.send(()).unwrap();
            let _same = InflightGuard::enter(&state, base.clone());
            done_tx.send(()).unwrap();
        });
        started_rx.recv().unwrap();
        assert!(done_rx.recv_timeout(Duration::from_millis(20)).is_err(), "same pipeline did not wait");
        drop(first);
        done_rx.recv_timeout(Duration::from_secs(1)).expect("waiter stayed blocked");
    });

    let retry = identity(b"retry", 0, 0, PipelineRoot::Whole, &[], "retry.pso");
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _failed = InflightGuard::enter(&state, retry.clone());
        panic!("simulated build failure");
    }));
    assert!(panicked.is_err());
    drop(InflightGuard::enter(&state, retry));
    assert!(state.0.lock().unwrap_or_else(|e| e.into_inner()).active.is_empty());
}

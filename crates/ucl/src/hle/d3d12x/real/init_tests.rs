#![cfg(feature = "t-d3d12x-real")]
use super::*;

/// Threads that ask at once share one device (each had made one and opened the memory windows
/// for it: GPU work on the one with the other's window addresses hung the GPU).
#[test]
fn threads_that_ask_at_once_get_one_device() {
    let all = std::sync::Barrier::new(4);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                all.wait();
                let _ = init();
            });
        }
    });
    assert!(OPENED.load(Ordering::Relaxed) <= 1, "{} devices were opened", OPENED.load(Ordering::Relaxed));
}

/// Each window of the widest layout keeps its GPU address for `uma_window_va`: with 8 places,
/// windows 8..15 had none, and their addresses went to the PC as they were.
#[test]
fn every_window_of_sixteen_has_a_place_for_its_gpu_address() {
    assert_eq!(UMA_WINDOW_VAS.len(), crate::gpu::uma::MAX_HEAP_WINDOWS);
}

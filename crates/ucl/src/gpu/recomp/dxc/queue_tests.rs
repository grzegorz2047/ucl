#![cfg(feature = "t-recomp")]
use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

fn job(name: &str, wanted: Wanted) -> Job {
    let (reply, _) = std::sync::mpsc::channel();
    Job {
        src: name.into(),
        entry: String::new(),
        profile: String::new(),
        extra: Vec::new(),
        reply,
        wanted,
        queue_stall: None,
    }
}

#[test]
fn wanted_dxc_jobs_overtake_background_fifo() {
    let mut jobs = VecDeque::from([
        job("background-1", Box::new(|| false)),
        job("wanted-1", Box::new(|| true)),
        job("wanted-2", Box::new(|| true)),
        job("background-2", Box::new(|| false)),
    ]);
    let order: Vec<_> = (0..4).map(|_| take_next_job(&mut jobs).unwrap().src).collect();
    assert_eq!(order, ["wanted-1", "wanted-2", "background-1", "background-2"]);
}

#[test]
fn queued_job_is_rechecked_after_foreground_promotion() {
    let wanted = Arc::new(AtomicBool::new(false));
    let check = wanted.clone();
    let mut jobs = VecDeque::from([
        job("background", Box::new(|| false)),
        job("promoted", Box::new(move || check.load(Ordering::Acquire))),
    ]);
    wanted.store(true, Ordering::Release);
    assert_eq!(take_next_job(&mut jobs).unwrap().src, "promoted");
    assert_eq!(take_next_job(&mut jobs).unwrap().src, "background");
}

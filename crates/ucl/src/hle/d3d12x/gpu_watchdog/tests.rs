#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn an_entry_packs_and_unpacks() {
    for (kind, work, frame) in [(1u8, 0u32, 0u64), (7, u32::MAX, 0x0FFF_FFFF), (3, 1234, 5), (PC_MESH, 9, 1)] {
        assert_eq!(unpack(pack(kind, work, frame)), (kind, work, frame as u32));
    }
    assert_eq!(kind_name(PC_MESH), "DispatchMesh");
    // a frame count past 28 bits wraps, and does not reach the work
    assert_eq!(unpack(pack(2, 7, 0x1_0000_0003)), (2, 7, 3));
    assert_eq!(work_of([4, 5, 6]), 120);
    assert_eq!(work_of([4, 0, 0]), 4, "an ExecuteIndirect's count");
    assert_eq!(work_of([0, 0, 0]), 1);
    assert_eq!(work_of([u32::MAX, u32::MAX, 2]), u32::MAX, "saturates");
}

#[test]
fn the_report_ranks_dispatches_by_groups_and_draws_by_calls() {
    let e = |pso, kind, work, frame| Entry { pso, kind, work, frame };
    let entries = [
        e(0x10, 3, 6, 1),      // draw
        e(0x20, 1, 100, 1),    // small dispatch
        e(0x30, 1, 4_000_000, 2), // a full-screen dispatch
        e(0x10, 3, 6, 2),
        e(0x20, 1, 100, 2),
        e(0x40, MESH, 12, 2),
    ];
    let lines = summarise(&entries, |pso| format!("p{pso:x}"));
    assert_eq!(lines[0], "recorded last: the last 6 draws and dispatches (frames 1 to 2), 4 pipelines");
    assert!(lines[1].contains("Dispatch 0x30 (p30): 1 calls, 4000000 in all, largest 4000000, last in frame 2"), "{}", lines[1]);
    assert!(lines[2].contains("Dispatch 0x20 (p20): 2 calls, 200 in all, largest 100"), "{}", lines[2]);
    assert!(lines[3].contains("draw 0x10 (p10): 2 calls"), "{}", lines[3]);
    assert!(lines[4].contains("DispatchMesh in two passes 0x40 (p40): 1 calls"), "{}", lines[4]);
    assert!(lines[5].starts_with("recorded last: the last 6 in order: draw 0x10 6; Dispatch 0x20 100; "), "{}", lines[5]);
    assert_eq!(summarise(&[], |_| String::new()), vec!["recorded last: no draw or dispatch recorded yet".to_string()]);
}

#[test]
fn the_report_keeps_to_a_few_pipelines_of_each_kind() {
    let entries: Vec<Entry> = (0..100).map(|k| Entry { pso: 0x1000 + k, kind: if k % 2 == 0 { 1 } else { 3 }, work: k as u32, frame: 1 }).collect();
    let lines = summarise(&entries, |_| String::new());
    // the head line, 24 dispatching pipelines, 12 drawing ones, the tail
    assert_eq!(lines.len(), 1 + 24 + 12 + 1);
    assert!(lines[1].contains("Dispatch 0x1062"), "the largest first: {}", lines[1]);
}

#[test]
fn a_stall_is_logged_when_it_passes_the_limit_every_5_s_and_when_it_ends() {
    // a call enters the driver at 1 s and returns 13 s later; the watch polls every 100 ms
    let (limit, began) = (2000, 1000u64);
    let (mut stall, mut said) = (Stall::default(), Vec::new());
    for now in (1100..=20_000u64).step_by(100) {
        let longest = (now < began + 13_000).then(|| (now - began, Call::Execute as u32, 7));
        let (next, say) = watch_step(stall, now, longest, limit);
        stall = next;
        if say != Say::Nothing {
            said.push((now, say));
        }
    }
    assert_eq!(said, vec![(3000, Say::Stalled(2000, 1, 7)), (8000, Say::Still(7000, 1, 7)), (13_000, Say::Still(12_000, 1, 7)), (14_000, Say::Returned(13_000))]);
    assert_eq!(stall, Stall::default());
}

#[test]
fn a_stall_ends_when_its_call_returns_and_another_is_in_the_driver() {
    let stalled = Stall { since: 1000, said: 3000 };
    assert_eq!(watch_step(Stall::default(), 3000, Some((1999, 1, 7)), 2000), (Stall::default(), Say::Nothing));
    assert_eq!(watch_step(Stall::default(), 3000, None, 2000), (Stall::default(), Say::Nothing));
    assert_eq!(watch_step(stalled, 4000, Some((3000, 1, 7)), 2000), (stalled, Say::Nothing), "the same call, said 1 s ago");
    assert_eq!(watch_step(stalled, 4000, Some((3, 2, 9)), 2000), (Stall::default(), Say::Returned(3000)), "that call returned, another began");
    // one past the limit already: logged at the next poll
    assert_eq!(watch_step(stalled, 6000, Some((2500, 2, 9)), 2000), (Stall::default(), Say::Returned(5000)));
    assert_eq!(watch_step(Stall::default(), 6100, Some((2600, 2, 9)), 2000), (Stall { since: 3500, said: 6100 }, Say::Stalled(2600, 2, 9)));
}

#[test]
fn a_held_submit_goes_on_when_the_hold_ends_and_at_once_inside_a_timed_call() {
    // (holds of their own: other tests' submits are not held)
    static HELD: AtomicBool = AtomicBool::new(true);
    let (tx, rx) = std::sync::mpsc::channel();
    let t = std::thread::spawn(move || {
        tx.send(()).unwrap();
        wait_while(&HELD);
        tx.send(()).unwrap();
    });
    rx.recv_timeout(Duration::from_secs(10)).expect("the thread runs");
    assert!(rx.recv_timeout(Duration::from_millis(300)).is_err(), "held");
    HELD.store(false, Ordering::Release);
    rx.recv_timeout(Duration::from_secs(10)).expect("goes on once the hold ends");
    t.join().unwrap();

    static HELD_TOO: AtomicBool = AtomicBool::new(true);
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _call = in_driver(Call::Present);
        assert!(in_timed_call(), "a slot was left for this thread");
        wait_while(&HELD_TOO);
        let _ = tx.send(());
    });
    let inside = rx.recv_timeout(Duration::from_secs(10));
    HELD_TOO.store(false, Ordering::Release);
    inside.expect("a thread inside a timed call is not held (it would wait on itself)");
}

#[test]
fn host_files_stop_read_restores_the_callers_vfs() {
    use crate::vfs_hooks::{host_path_test::check, without_vfs};
    use std::io::Write;
    let path = std::env::temp_dir().join(format!("ucl-host-stop-{}", std::process::id()));
    assert_eq!(check(&path, read_stop_file).unwrap_err().kind(), std::io::ErrorKind::NotFound);
    let mut out = std::fs::File::create_new(&path).unwrap();
    out.write_all(b"end").unwrap();
    drop(out);
    let bytes = check(&path, read_stop_file).unwrap();
    let nested = without_vfs(|| check(&path, read_stop_file)).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(nested, bytes);
    assert_eq!(stop_wanted(&bytes), Some(false));
}

#[test]
fn a_stop_file_says_whether_the_driver_reported_an_error() {
    assert_eq!(stop_wanted(b""), None, "made, not yet written");
    assert_eq!(stop_wanted(b" \r\n\t"), None);
    assert_eq!(stop_wanted(b"fault 2026-11-25T05:36:37\r\n"), Some(true));
    assert_eq!(stop_wanted(b"  FAULT"), Some(true));
    assert_eq!(stop_wanted(b"end"), Some(false));
    assert_eq!(stop_wanted(b"faul"), Some(false));
    assert_eq!(stop_wanted(b"\xEF\xBB\xBFfault\r\n"), Some(true), "a UTF-8 BOM");
    assert_eq!(stop_wanted(b"\xEF\xBB\xBF"), None);
    let utf16 = |s: &str, bom: bool| -> Vec<u8> { bom.then_some([0xFF, 0xFE]).into_iter().flatten().chain(s.encode_utf16().flat_map(u16::to_le_bytes)).collect() };
    for bom in [true, false] {
        assert_eq!(stop_wanted(&utf16("fault\r\n", bom)), Some(true), "UTF-16 LE, BOM {bom}");
        assert_eq!(stop_wanted(&utf16("  Fault", bom)), Some(true), "UTF-16 LE, BOM {bom}");
        assert_eq!(stop_wanted(&utf16("end\r\n", bom)), Some(false), "UTF-16 LE, BOM {bom}");
    }
    assert_eq!(stop_wanted(&utf16(" \r\n", true)), None);
}

#[test]
fn a_thread_in_the_driver_is_seen_until_it_returns() {
    // (its own thread: the slot is the thread's)
    std::thread::spawn(|| {
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        let seen = |now: u64| (0..SLOTS).any(|k| TID[k].load(Ordering::Relaxed) == tid && SINCE[k].load(Ordering::Relaxed) != 0 && now >= SINCE[k].load(Ordering::Relaxed));
        {
            let _call = in_driver(Call::Execute);
            assert!(seen(now_ms()));
            // a call inside it is the outer one's time and does not end it
            drop(in_driver(Call::Present));
            assert!(seen(now_ms()));
            assert!(longest_call(now_ms() + 5000).is_some_and(|(ms, _, _)| ms >= 5000));
        }
        assert!(!seen(now_ms()));
    })
    .join()
    .unwrap();
}

#[test]
fn the_ring_holds_what_was_noted_last() {
    // (other tests of the crate may note work too: only what this one put in is looked for)
    note(0xABCD_0001, MESH, [7, 0, 0]);
    note(0xABCD_0002, 1, [3, 5, 2]);
    let snap = snapshot();
    let a = snap.iter().rposition(|e| e.pso == 0xABCD_0001).expect("noted");
    let b = snap.iter().rposition(|e| e.pso == 0xABCD_0002).expect("noted");
    assert!(a < b, "oldest first");
    assert_eq!((snap[a].kind, snap[a].work), (MESH, 7));
    assert_eq!((snap[b].kind, snap[b].work), (1, 30));
}

#[test]
fn watch_tid_matcher_rejects_zero_and_mismatch() {
    assert!(!matches_tid(0, 0));
    assert!(!matches_tid(0, 1234));
    assert!(!matches_tid(1234, 5678));
    assert!(matches_tid(1234, 1234));
}

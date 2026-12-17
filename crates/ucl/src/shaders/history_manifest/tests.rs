#![cfg(feature = "t-core-host")]
use super::*;

const EVENTS: &str = "# ucl pso manifest v1: seq\n0\t0\tuse\t0000000000000009\tcompute\tready\n1\t0\tuse\t0000000000000002\tgraphics\tcold\n2\t1\tbuild\tcompute\t100\t-\t-\t2\t0\n3\t2\tuse\t0000000000000001\tcompute\tcold\n4\t2\tuse\t0000000000000009\tcompute\tcold\n5\t2\tpresent\t1\n6\t3\tuse\t0000000000000003\tcompute\tcold\n7\t3\tpresent\t2\n";

#[test]
fn selects_compute_first_uses_in_order_through_exact_present() {
    assert_eq!(compute_prefix(EVENTS.as_bytes(), 1).unwrap(), [9, 1]);
    assert_eq!(compute_prefix(EVENTS.as_bytes(), 2).unwrap(), [9, 1, 3]);
    let exact = format!("{HEADER}seq\n0\t0\tuse\t0000000000000009\tcompute\tcold\t0000000000000042\n1\t0\tpresent\t1\n");
    assert_eq!(compute_prefix(exact.as_bytes(), 1).unwrap(), [9]);
    assert!(compute_prefix(EVENTS.as_bytes(), 4).unwrap_err().contains("no recorded present 4"));
}

#[test]
fn selects_exact_graphics_recipes_and_ignores_legacy_ambiguous_ones() {
    let events = format!(
        "{HEADER}seq\n0\t0\tuse\t0000000000000001\tgraphics\tcold\n1\t0\tuse\t0000000000000001\tgraphics\tcold\t00000000000000a1\n2\t0\tuse\t0000000000000002\tcompute\tready\t-\n3\t0\tuse\t0000000000000003\tgraphics\tready\t00000000000000a1\n4\t0\tuse\t0000000000000003\tgraphics\tready\t00000000000000a2\n5\t0\tpresent\t1\n"
    );
    assert_eq!(
        history_prefix(events.as_bytes(), HistoryCutoff::Present(1)).unwrap(),
        HistorySelection { compute: vec![2], graphics: vec![0xa1, 0xa2] }
    );
    let malformed = format!("{HEADER}seq\n0\t0\tuse\t0000000000000001\tgraphics\tcold\tnot-a-recipe\n1\t0\tpresent\t1\n");
    assert!(history_prefix(malformed.as_bytes(), HistoryCutoff::Present(1)).is_err());
}

#[test]
fn rejects_corrupt_prefix_and_accepts_empty_prefix() {
    let empty = "# ucl pso manifest v1: seq\n0\t0\tpresent\t1\n";
    assert!(compute_prefix(empty.as_bytes(), 1).unwrap().is_empty());
    for bad in ["1\t0\tpresent\t1", "0", "0\t0\tuse\tbad\tcompute\tcold", "0\t0\tunknown"] {
        let manifest = format!("{HEADER}seq\n{bad}\n1\t1\tpresent\t1\n");
        assert!(compute_prefix(manifest.as_bytes(), 1).is_err());
    }
    assert!(compute_prefix(b"unknown\n0\t0\tpresent\t1\n".as_slice(), 1).is_err());
}

#[test]
fn resolves_records_in_manifest_order_when_input_order_is_reversed() {
    let root = std::env::temp_dir().join(format!("ucl-milestone-order-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let first = super::super::tests::compute_sample();
    let mut second = first.clone();
    *second.last_mut().unwrap() ^= 1;
    let keys = [shaders_key(std::slice::from_ref(&first)), shaders_key(std::slice::from_ref(&second))];
    let paths = [root.join("second.bin"), root.join("first.bin")];
    std::fs::write(&paths[0], second).unwrap();
    std::fs::write(&paths[1], first).unwrap();
    let result = record_indices(&Input::Files(paths.to_vec()), &keys);
    for path in paths { std::fs::remove_file(path).unwrap(); }
    std::fs::remove_dir(root).unwrap();
    assert_eq!(result.unwrap(), [1, 0]);
}

#[test]
fn resolves_records_across_all_title_inputs() {
    let root = std::env::temp_dir().join(format!("ucl-milestone-inputs-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let first = super::super::tests::compute_sample();
    let mut second = first.clone();
    *second.last_mut().unwrap() ^= 1;
    let keys = [shaders_key(std::slice::from_ref(&second)), shaders_key(std::slice::from_ref(&first))];
    let paths = [root.join("first.bin"), root.join("second.bin")];
    std::fs::write(&paths[0], first).unwrap();
    std::fs::write(&paths[1], second).unwrap();
    let inputs = [Input::Files(vec![paths[0].clone()]), Input::Files(vec![paths[1].clone()])];
    let result = record_locations(&inputs, &keys);
    for path in paths { std::fs::remove_file(path).unwrap(); }
    std::fs::remove_dir(root).unwrap();
    assert_eq!(result.unwrap(), [(1, 0), (0, 0)]);
}

#[test]
fn reports_all_unmatched_keys_in_first_use_order() {
    let error = record_indices(&Input::Files(vec![]), &[9, 1]).unwrap_err();
    assert!(error.contains("0000000000000009, 0000000000000001"));
}

#[test]
fn tail_record_selection_keeps_available_sources_and_reports_the_rest() {
    let root = std::env::temp_dir().join(format!("ucl-milestone-tail-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let code = super::super::tests::compute_sample();
    let key = shaders_key(std::slice::from_ref(&code));
    let path = root.join("compute.bin");
    std::fs::write(&path, code).unwrap();
    let (selected, missing) = available_records(&[Input::Files(vec![path.clone()])], &[9, key, 1]);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
    assert_eq!(selected, [(key, 0, 0)]);
    assert_eq!(missing, [9, 1]);
}

#[test]
fn rejects_a_prefix_over_the_startup_limit() {
    let mut events = format!("{HEADER}seq\n");
    for key in 1..=MAX_PIPELINES + 1 {
        events.push_str(&format!("{}\t0\tuse\t{key:016x}\tcompute\tcold\n", key - 1));
    }
    events.push_str(&format!("{}\t0\tpresent\t1\n", MAX_PIPELINES + 1));
    assert!(compute_prefix(events.as_bytes(), 1).unwrap_err().contains("500-pipeline startup limit"));

    let mut tail = events;
    tail.push_str(&format!("{}\t1\tuse\t000000000000ffff\tcompute\tcold\n", MAX_PIPELINES + 2));
    assert_eq!(
        history_prefix(tail.as_bytes(), HistoryCutoff::Tail).unwrap().compute,
        [0xffff]
    );
}

#[test]
fn launch_options_are_opt_in_bounded_and_strict() {
    assert!(launch_options(None, None).unwrap().is_none());
    let options = launch_options(Some("64"), None).unwrap().unwrap();
    assert_eq!(options.cutoff, HistoryCutoff::Present(64));
    assert_eq!(options.budget, Duration::from_secs(15));
    assert_eq!(launch_options(Some("TAIL"), None).unwrap().unwrap().cutoff, HistoryCutoff::Tail);
    assert_eq!(launch_options(Some("8"), Some("3")).unwrap().unwrap().budget, Duration::from_secs(3));
    for (present, seconds) in [(Some("0"), None), (Some("bad"), None), (Some("1"), Some("0")), (Some("1"), Some("bad"))] {
        assert!(launch_options(present, seconds).is_err());
    }
}

#[test]
fn selects_first_uses_after_the_last_present_when_tail_is_requested() {
    let tail = format!("{EVENTS}8\t4\tuse\t0000000000000004\tcompute\tcold\n");
    assert_eq!(
        history_prefix(tail.as_bytes(), HistoryCutoff::Tail).unwrap(),
        HistorySelection { compute: vec![4], graphics: Vec::new() }
    );
}

#[test]
fn history_timing_tracks_slow_and_total_driver_calls() {
    let mut timing = HistoryTiming::new(Instant::now(), Duration::from_secs(5));
    timing.record("compute", 1, Duration::from_millis(900));
    timing.record("mesh", 2, Duration::from_millis(1200));
    assert_eq!(timing.count, 2);
    assert_eq!(timing.slow, 1);
    assert_eq!(timing.total, Duration::from_millis(2100));
    assert_eq!(timing.max, Duration::from_millis(1200));
}
